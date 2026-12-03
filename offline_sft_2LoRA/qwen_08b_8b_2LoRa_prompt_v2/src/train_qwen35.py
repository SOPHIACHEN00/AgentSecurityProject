"""Text-only Qwen3.5 SFT with the optimizer and padding used by its 1LoRA reference."""
import json
import math

import torch
from torch.nn import functional as F
from peft import LoraConfig, get_peft_model
from transformers import get_linear_schedule_with_warmup

from prepare import SEED, SETTINGS, STAGE_LABELS


def encode_rows(tokenizer, rows, label_ids):
    examples = []
    for row in rows:
        text = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        prefix = tokenizer.encode(text, add_special_tokens=False)
        answer = row["completion"][0]["content"]
        ids = tokenizer.encode(text + answer + tokenizer.eos_token, add_special_tokens=False)
        if ids != prefix + label_ids[answer] + [tokenizer.eos_token_id]:
            raise ValueError(f"Answer token boundary mismatch on dataset line {row['dataset_line']}")
        if len(ids) > SETTINGS["sft"]["max_length"]:
            raise ValueError(f"Context limit exceeded on dataset line {row['dataset_line']}")
        examples.append(torch.tensor(ids, dtype=torch.long))
    return examples


def pack(examples, pad_id):
    ids = torch.nn.utils.rnn.pad_sequence(examples, batch_first=True, padding_value=pad_id,
                                          padding_side="left")
    lengths = torch.tensor([len(x) for x in examples])
    mask = torch.arange(ids.shape[1]) >= ids.shape[1] - lengths[:, None]
    return ids, mask.long()


def loss_sum(model, packed, *, verify=False):
    ids, mask = (tensor.to(model.device) for tensor in packed)
    targets = ids[:, -2:]
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=3).logits
    loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                           targets.reshape(-1), reduction="sum")
    if verify:
        labels = torch.full_like(ids, -100)
        labels[:, -2:] = targets
        ref = model(input_ids=ids, attention_mask=mask, use_cache=False, labels=labels).loss
        torch.testing.assert_close(loss/targets.numel(), ref.float(), atol=5e-4, rtol=2e-3)
    return loss


@torch.inference_mode()
def measure(model, partitions, step, out):
    previous = model.training
    model.eval()
    result = {"step": step}
    try:
        with torch.random.fork_rng(devices=[model.device]):
            for name, batches in partitions.items():
                tokens = sum(2*len(ids) for ids, _ in batches)
                total = sum(loss_sum(model, b, verify=step==0 and i==0).item() for i, b in enumerate(batches))
                result[name] = total/tokens
                result[name+"_tokens"] = tokens
    finally:
        model.train(previous)
    with (out/"fold-loss.jsonl").open("a", encoding="utf8") as f:
        print(json.dumps(result, allow_nan=False), file=f)
    print(f"Measured step {step}: train {result['training']:.5f}, validation {result['validation']:.5f}", flush=True)


def train_adapter(model, tokenizer, stage, train, held, smoke, work):
    config = SETTINGS["sft"]
    model = get_peft_model(model, LoraConfig(**SETTINGS["lora"]))
    model.peft_config["default"].base_model_name_or_path = SETTINGS["model"]["id"]
    model.peft_config["default"].revision = SETTINGS["model"]["revision"]
    label_ids = {s: tokenizer.encode(s, add_special_tokens=False) for s in STAGE_LABELS[stage]}
    if any(len(t) != 1 or tokenizer.decode(t) != s for s, t in label_ids.items()) or len({t[0] for t in label_ids.values()}) != 2:
        raise ValueError(f"Expected two distinct single-token stage labels, received {label_ids}")
    partitions = {}
    encoded = {}
    size = SETTINGS["loss_measurement"]["batch_size"]
    for name, rows in (("training", train), ("validation", held)):
        encoded[name] = encode_rows(tokenizer, rows, label_ids)
        ordered = sorted(range(len(rows)), key=lambda i: len(encoded[name][i]))
        batches = []
        for start in range(0, len(rows), size):
            indices = ordered[start:start+size]
            packed = pack([encoded[name][i] for i in indices], tokenizer.pad_token_id)
            expected = [[label_ids[rows[i]["completion"][0]["content"]][0], tokenizer.eos_token_id] for i in indices]
            if packed[0][:, -2:].tolist() != expected or not packed[1][:, -2:].all():
                raise ValueError("The padded batch does not supervise the complete answer and end-of-turn")
            batches.append(packed)
        partitions[name] = batches
    micro = config["per_device_train_batch_size"]
    effective = micro * config["gradient_accumulation_steps"]
    steps_per_epoch = math.ceil(len(train)/effective)
    steps = SETTINGS["smoke_steps"] if smoke else config["num_train_epochs"]*steps_per_epoch
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    schedule = get_linear_schedule_with_warmup(optimizer, math.ceil(config["warmup_ratio"]*steps), steps)
    history = []
    model.train()
    if smoke:
        model.eval()
        with torch.no_grad():
            for batches in partitions.values():
                loss_sum(model, batches[0], verify=True)
        model.train()
    else:
        measure(model, partitions, 0, work)
    for epoch in range(config["num_train_epochs"]):
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED+epoch)).tolist()
        for start in range(0, len(order), effective):
            group = [encoded["training"][i] for i in order[start:start+effective]]
            total = 0.0
            for pos in range(0, len(group), micro):
                packed = pack(group[pos:pos+micro], tokenizer.pad_token_id)
                loss = loss_sum(model, packed)/(2*len(group))
                loss.backward()
                total += loss.item()
            norm = torch.nn.utils.clip_grad_norm_(params, config["max_grad_norm"], error_if_nonfinite=True)
            step = len(history)+1
            history.append(dict(step=step, epoch=epoch+min(start+effective,len(order))/len(order),
                                loss=total, grad_norm=norm.item(), learning_rate=optimizer.param_groups[0]["lr"]))
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            if not smoke and (step%SETTINGS["loss_measurement"]["every_steps"]==0 or step==steps):
                measure(model, partitions, step, work)
            if step==steps:
                break
        if len(history)==steps:
            break
    if len(history)!=steps or not any(p.detach().count_nonzero().item() for n,p in model.named_parameters() if "lora_B." in n):
        raise RuntimeError("The fit did not complete or LoRA weights did not update")
    (work/"trainer_state.json").write_text(json.dumps({"log_history":history}, allow_nan=False)+"\n",encoding="utf8")
    model.save_pretrained(work/"adapter", save_embedding_layers=False)
    return model, dict(steps=steps, train_rows=len(train), validation_rows=len(held),
                       mask_verified=len(train)+len(held), label_token_ids=label_ids,
                       max_tokens=max(len(x) for part in encoded.values() for x in part))
