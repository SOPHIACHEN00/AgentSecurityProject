"""Train or evaluate one stage of the selected model on the frozen query groups."""
import argparse
import json
import math
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare import RUN, SEED, SETTINGS, STAGE_LABELS, digest, jsonl, read_views, store_bytes
from model_io import decode, encode_dataset, load_model, verify_supervision


def train_adapter(model, tokenizer, stage, train, held, smoke, work):
    from peft import LoraConfig, TaskType, get_peft_model
    from trl import SFTConfig, SFTTrainer
    from loss_monitor import FoldLoss

    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, **SETTINGS["lora"]))
    model.peft_config["default"].base_model_name_or_path = SETTINGS["model"]["id"]
    model.peft_config["default"].revision = SETTINGS["model"]["revision"]

    label_ids = {s: tokenizer.encode(s, add_special_tokens=False) for s in STAGE_LABELS[stage]}
    if any(len(ids) != 1 for ids in label_ids.values()) or len({ids[0] for ids in label_ids.values()}) != 2:
        raise ValueError(f"The two labels must have distinct single-token representations: {label_ids}")
    train_ds, held_ds = (encode_dataset(rows, tokenizer, label_ids) for rows in (train, held))
    sft = SETTINGS["sft"]
    config = SFTConfig(output_dir=str(work), seed=SEED, data_seed=SEED,
                       dataset_kwargs={"skip_prepare_dataset": True},
                       max_steps=SETTINGS["smoke_steps"] if smoke else -1, **sft)
    trainer = SFTTrainer(model=model, args=config, processing_class=tokenizer, train_dataset=train_ds)
    for ds, rows in ((train_ds, train), (held_ds, held)):
        verify_supervision(ds, trainer.data_collator, rows, tokenizer, sft["per_device_train_batch_size"])
    if not smoke:
        trainer.add_callback(FoldLoss(train_ds, held_ds, trainer.data_collator, work, **SETTINGS["loss_measurement"]))
    trainer.train()
    batch = sft["per_device_train_batch_size"] * sft["gradient_accumulation_steps"]
    expected = SETTINGS["smoke_steps"] if smoke else sft["num_train_epochs"] * math.ceil(len(train)/batch)
    history = trainer.state.log_history
    if trainer.state.global_step != expected or any(not math.isfinite(row[k]) for row in history
                                                    for k in ("loss", "grad_norm") if k in row):
        raise RuntimeError("Unexpected step count or nonfinite training log")
    if not any(p.detach().count_nonzero().item() for name,p in model.named_parameters() if "lora_B." in name):
        raise RuntimeError("The adapter did not update")
    trainer.state.save_to_json(str(work / "trainer_state.json"))
    model.save_pretrained(work / "adapter", save_embedding_layers=False)
    info = dict(steps=expected, train_rows=len(train), validation_rows=len(held),
                mask_verified=len(train)+len(held), label_token_ids=label_ids,
                max_tokens=max(len(x) for ds in (train_ds,held_ds) for x in ds["input_ids"]))
    return model, info


def routed_examples(rows, folder, info):
    done = json.loads((folder / "done.json").read_bytes())
    if any(done.get(k) != v for k,v in {**info,"stage":"gate"}.items()):
        raise ValueError("Gate and consent runs use different settings, data, prompts or folds")
    predictions = [json.loads(line) for line in (folder / "predictions.jsonl").read_bytes().splitlines()]
    routed = []
    for row, p in zip(rows, predictions, strict=True):
        if any(row[k] != p[k] for k in ("dataset_line", "query_id", "source", "fold", "gold")):
            raise ValueError("Gate predictions are not aligned with held-out inputs")
        if p["prediction"] == "Yes":
            routed.append(row)
    return routed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "raw", "fold"))
    parser.add_argument("stage", choices=STAGE_LABELS)
    parser.add_argument("--fold", type=int, choices=range(1,6), default=1)
    args = parser.parse_args()
    manifest, views = read_views()
    stem = f"fold-{args.fold}" if args.mode == "fold" else args.mode
    folder = RUN / stem
    dest = folder / args.stage
    info = dict(experiment=SETTINGS["experiment"], mode=args.mode, stage=args.stage,
                fold=args.fold if args.mode != "raw" else None, seed=SEED,
                model=SETTINGS["model"]["id"], revision=SETTINGS["model"]["revision"],
                settings_sha256=digest(json.dumps(SETTINGS,sort_keys=True).encode()),
                dataset_sha256=manifest["original_sha256"], fold_sha256=manifest["fold_sha256"],
                stage_hashes=manifest["stage_sha256"])
    if dest.exists():
        done = json.loads((dest / "done.json").read_bytes())
        if any(done.get(k) != v for k,v in info.items()):
            raise ValueError(f"Inputs or settings differ from the completed stage in {dest}")
        if not (dest/"predictions.jsonl").is_file() or (args.mode != "raw" and
                                                        not (dest/"adapter/adapter_model.safetensors").is_file()):
            raise ValueError(f"Incomplete stage files in {dest}")
        print(f"Reusing {stem}/{args.stage} from this experiment")
        return

    import torch
    from transformers import set_seed

    set_seed(SEED)
    model, tokenizer = load_model()  # Each stage/fold starts from the frozen server checkpoint.
    evaluation = [r for r in views["gate"] if args.mode == "raw" or r["fold"] == args.fold]
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp) / args.stage
        work.mkdir()
        training = {}
        if args.mode != "raw":
            train = [r for r in views[args.stage] if r["fold"] != args.fold]
            held = [r for r in views[args.stage] if r["fold"] == args.fold]
            if {r["query_id"] for r in train} & {r["query_id"] for r in evaluation}:
                raise ValueError("Overlapping training and held-out queries")
            fit = train_adapter
            if SETTINGS["model"]["backend"] == "qwen35":
                from train_qwen35 import train_adapter as fit
            model, training = fit(model, tokenizer, args.stage, train, held, args.mode=="smoke", work)
        if args.mode == "smoke":
            evaluation = [next(r for r in held if r["completion"][0]["content"] == label)
                          for label in STAGE_LABELS[args.stage]]
        elif args.stage == "consent":
            evaluation = routed_examples(evaluation, folder / "gate", info)
        pred = decode(model, tokenizer, args.stage, evaluation)
        if args.mode == "smoke":
            training["valid_smoke_outputs"] = sum(p["prediction"] in STAGE_LABELS[args.stage] for p in pred)
            print(f"Smoke {args.stage}: label tokens {training['label_token_ids']}, "
                  f"valid outputs {training['valid_smoke_outputs']}/{len(pred)}", flush=True)
        (work / "predictions.jsonl").write_bytes(jsonl(pred))
        (work / "done.json").write_text(json.dumps(dict(**info, **training, predictions=len(pred)),
                                                   indent=2, allow_nan=False)+"\n", encoding="utf8")
        if args.mode == "smoke" and args.stage == "gate":
            import transformers, peft
            packages = ["torch", "accelerate"]
            if SETTINGS["model"]["backend"] == "trl":
                packages += ["trl", "datasets"]
            versions = {k: version(k) for k in packages}
            versions.update(transformers=transformers.__version__, peft=peft.__version__)
            env = dict(model=SETTINGS["model"]["id"], revision=SETTINGS["model"]["revision"],
                       gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, versions=versions)
            store_bytes(RUN / "environment.json", (json.dumps(env, indent=2)+"\n").encode())
        work.rename(dest)
    print(f"Completed {stem}/{args.stage} ({len(pred)} predictions)", flush=True)


if __name__ == "__main__":
    main()
