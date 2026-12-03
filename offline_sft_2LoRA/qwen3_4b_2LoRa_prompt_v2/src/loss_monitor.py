"""Measure comparable answer-token losses at fixed weights without changing the training schedule."""
import json
import math

import torch
from torch.nn import functional as F
from transformers import TrainerCallback


class FoldLoss(TrainerCallback):
    def __init__(self, train, validation, collate, out, batch_size=16, every_steps=32):
        self.out = out / "fold-loss.jsonl"
        self.every_steps = every_steps
        self.batches = {}
        for name, dataset in (("training", train), ("validation", validation)):
            rows = sorted(dataset, key=lambda row: len(row["input_ids"]))
            batches = []
            for start in range(0, len(rows), batch_size):
                batch = collate(rows[start:start + batch_size])
                labels = batch.pop("labels")[:, 1:]
                i, token = (labels != -100).nonzero(as_tuple=True)
                positions, j = token.unique(sorted=True, return_inverse=True)
                batches.append((batch, positions, i, j, labels[i, token]))
            self.batches[name] = batches

    @torch.inference_mode()
    def measure(self, state, model):
        previous = model.training
        model.eval()
        record = {"step": state.global_step}
        try:
            with torch.random.fork_rng(devices=[model.device]):
                for name, batches in self.batches.items():
                    total = torch.zeros((), device=model.device, dtype=torch.float64)
                    count = 0
                    for idx, (cpu, positions, i, j, gold) in enumerate(batches):
                        batch = {k: v.to(model.device) for k, v in cpu.items()}
                        pred = model(**batch, logits_to_keep=positions.to(model.device), use_cache=False).logits
                        loss = F.cross_entropy(pred[i.to(model.device), j.to(model.device)].float(),
                                               gold.to(model.device), reduction="sum")
                        if state.global_step == 0 and idx == 0:
                            labels = torch.full_like(batch["input_ids"], -100)
                            labels[i.to(model.device), (positions[j] + 1).to(model.device)] = gold.to(model.device)
                            reference = model(**batch, labels=labels, use_cache=False).loss
                            torch.testing.assert_close(loss / len(gold), reference.float(), rtol=2e-3, atol=5e-4)
                        total += loss
                        count += len(gold)
                    value = total.item() / count
                    if not math.isfinite(value):
                        raise ValueError("Non-finite measured loss")
                    record[name] = value
                    record[name + "_tokens"] = count
        finally:
            model.train(previous)
        with self.out.open("a", encoding="utf8") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")

    def on_train_begin(self, args, state, control, model, **kwargs):
        self.measure(state, model)

    def on_step_end(self, args, state, control, model, **kwargs):
        if state.global_step % self.every_steps == 0 or state.global_step == state.max_steps:
            self.measure(state, model)
