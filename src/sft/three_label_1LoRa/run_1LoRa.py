"""Run a three-label smoke test, raw baseline, or grouped fold with Qwen3."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import set_seed
from trl import SFTConfig, SFTTrainer

from prepare_1LoRa import DATA, LABELS, dataset, label, run_directory
from monitor_1LoRa import FoldLoss
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import MODELS, load_model, write_json
from evaluate import predict
from train import encode, verify_supervision


def classify(raw):
    answer = raw.strip()
    return answer if answer in LABELS else "Invalid"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["smoke", "raw", "fold"])
    p.add_argument("--model", choices=MODELS, default="4b")
    p.add_argument("--fold", type=int, choices=range(1,6), default=1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    plan_bytes = (run_directory("4b", args.seed) / "plan.json").read_bytes()
    plan = json.loads(plan_bytes)
    if plan["sha256"] != hashlib.sha256(DATA.read_bytes()).hexdigest():
        raise ValueError("Dataset changed since prepare-only")
    run = run_directory(args.model, args.seed)
    run.mkdir(parents=True, exist_ok=True)
    dest = run / "plan.json"
    if dest.exists():
        if dest.read_bytes() != plan_bytes:
            raise ValueError("Different fold assignment in model output directory")
    else:
        dest.write_bytes(plan_bytes)
    rows = dataset()
    train = [r for r in rows if plan["assignment"][r["query_id"]] != args.fold]
    held = [r for r in rows if plan["assignment"][r["query_id"]] == args.fold]
    directory = f"fold-{args.fold}" if args.stage == "fold" else args.stage
    out = run / directory
    model_id, revision, batch, accumulation = MODELS[args.model]
    info = dict(stage=args.stage, model=model_id, revision=revision, seed=args.seed,
                dataset_sha256=plan["sha256"])
    if (out / "done.json").exists():
        done = json.loads((out / "done.json").read_bytes())
        if any(done.get(k) != v for k, v in info.items()):
            raise ValueError(f"Different experiment in {out}")
        return
    out.mkdir(exist_ok=True)
    if (out / "fold-loss.jsonl").exists():
        raise RuntimeError("Move the incomplete attempt aside before retrying")
    set_seed(args.seed)
    model, tok = load_model(args.model)
    if args.stage == "raw":
        evaluation = rows
    else:
        model.config.use_cache = False
        model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16,
                               lora_dropout=.05, bias="none", target_modules=["q_proj","k_proj","v_proj","o_proj"]))
        model.peft_config["default"].base_model_name_or_path = model_id
        model.peft_config["default"].revision = revision
        train_ds, val_ds = [encode(part, tok, 1024) for part in (train, held)]
        max_tokens = max(len(ids) for ds in (train_ds,val_ds) for ids in ds["input_ids"])
        limit = 512 if max_tokens <= 512 else 1024
        smoke = args.stage == "smoke"
        cfg = SFTConfig(output_dir=str(out), seed=args.seed, data_seed=args.seed,
                        max_length=limit, dataset_kwargs={"skip_prepare_dataset":True},
                        packing=False, completion_only_loss=True, bf16=True, fp16=False,
                        gradient_checkpointing=False, per_device_train_batch_size=batch,
                        gradient_accumulation_steps=accumulation, num_train_epochs=2,
                        max_steps=5 if smoke else -1, learning_rate=5e-5, warmup_ratio=.05,
                        lr_scheduler_type="linear", optim="adamw_torch", weight_decay=0,
                        report_to="none", disable_tqdm=True, logging_steps=1,
                        logging_nan_inf_filter=False, save_strategy="no", eval_strategy="no")
        trainer = SFTTrainer(model=model, args=cfg, processing_class=tok, train_dataset=train_ds)
        for ds, part in ((train_ds,train),(val_ds,held)):
            verify_supervision(ds, trainer.data_collator, part, tok, batch)
        if not smoke:
            trainer.add_callback(FoldLoss(train_ds, val_ds, trainer.data_collator, out,
                                          batch_size=4 * batch))
        trainer.train()
        expected = 5 if smoke else 2*math.ceil(len(train)/(batch*accumulation))
        if trainer.state.global_step != expected or any(not math.isfinite(entry[key])
                for entry in trainer.state.log_history for key in ("loss","grad_norm") if key in entry):
            raise RuntimeError("Unexpected training steps or nonfinite training metrics")
        trainer.state.save_to_json(str(out / "trainer_state.json"))
        model.save_pretrained(out / "adapter", save_embedding_layers=False)
        info.update(steps=expected, max_tokens=max_tokens, max_length=limit, mask_verified=len(rows),
                    microbatch=batch, gradient_accumulation_steps=accumulation,
                    label_token_ids={k:tok.encode(k,add_special_tokens=False) for k in LABELS})
        evaluation = held if not smoke else [next(r for r in held if label(r)==k) for k in LABELS]
    model.eval()
    predictions = predict(model,tok,evaluation)
    assert [classify(k) for k in (*LABELS,"unknown")] == [*LABELS,"Invalid"]
    with (out / "predictions.jsonl").open("w",encoding="utf8") as stream:
        for pred,row in zip(predictions,evaluation,strict=True):
            pred.update(prediction=classify(pred["raw"]), source=row["source"],
                        fold=plan["assignment"][row["query_id"]])
            print(json.dumps(pred,ensure_ascii=False),file=stream)
    write_json(out / "done.json", dict(**info,n=len(predictions)))


if __name__ == "__main__":
    main()
