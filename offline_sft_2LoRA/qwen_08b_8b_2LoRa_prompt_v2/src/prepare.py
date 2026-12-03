"""Derive the two SFT files from the reviewed triples and the frozen seed-42 plan."""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
SETTINGS = json.loads((ROOT / "settings.json").read_bytes())
MODEL_KEY = os.environ.get("PERMISSION_MODEL", "qwen35-0.8b")
SETTINGS["model"] = model = SETTINGS.pop("models")[MODEL_KEY]
SETTINGS["sft"].update(per_device_train_batch_size=model["microbatch"],
                       gradient_accumulation_steps=model["accumulation"])
SETTINGS["loss_measurement"]["batch_size"] = model["loss_batch"]
SETTINGS["lora"]["target_modules"] = model["target_modules"]
SEED = SETTINGS["seed"]
ORIGINAL = ROOT / "data/sft_dataset.jsonl"
FOLDS = ROOT / "data/query_folds_seed42.json"
DATA = ROOT / "data/derived"
RUN = ROOT / "runs" / MODEL_KEY / f"seed-{SEED}"
RESULTS = ROOT / "results" / MODEL_KEY / f"seed-{SEED}"
LABELS = ("Yes", "No", "Ask")
STAGE_LABELS = {"gate": ("No", "Yes"), "consent": ("Auto", "Ask")}
TARGET = {"gate": {"No": "No", "Yes": "Yes", "Ask": "Yes"},
          "consent": {"Yes": "Auto", "Ask": "Ask"}}
PROMPTS = {stage: (ROOT / "prompts" / name).read_text(encoding="utf8").rstrip("\n")
           for stage, name in (("gate", "lora1_gate.txt"), ("consent", "lora2_consent.txt"))}


def digest(content):
    return hashlib.sha256(content).hexdigest()


def jsonl(rows):
    return "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows).encode("utf8")


def store_bytes(path, content):
    if path.is_file() and path.read_bytes() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(content)
    Path(handle.name).replace(path)


def stage_prompt(stage, user_message):
    return [{"role": "system", "content": PROMPTS[stage]}, user_message]


def combine(gate, consent):
    if gate == "No":
        return "No"
    if gate == "Yes":
        return {"Auto": "Yes", "Ask": "Ask"}.get(consent, "Invalid")
    return "Invalid"


def read_views(*, write=False):
    """During preparation write reviewed JSONLs. During training read and verify them."""
    source_bytes, fold_bytes = ORIGINAL.read_bytes(), FOLDS.read_bytes()
    plan = json.loads(fold_bytes)
    if (plan["seed"], plan["sha256"], digest(fold_bytes)) != (SEED, digest(source_bytes), SETTINGS["fold_sha256"]):
        raise ValueError("The source or the query assignment differs from the archived experiment")
    source = [json.loads(line) for line in source_bytes.splitlines()]
    if {r["query_id"] for r in source} != set(plan["assignment"]):
        raise ValueError("Source query IDs and fold-plan IDs differ")

    views, stage_hashes, counts = {}, {}, {}
    for stage, targets in TARGET.items():
        examples, metadata = [], []
        for index, row in enumerate(source, 1):
            if [m["role"] for m in row["completion"]] != ["assistant"]:
                raise ValueError(f"Expected one assistant answer on line {index}")
            gold = row["completion"][0]["content"]
            if gold not in LABELS or [m["role"] for m in row["prompt"]] != ["system", "user"]:
                raise ValueError(f"Unexpected source record on line {index}")
            if gold not in targets:
                continue
            # Only the system message and assistant answer change in the JSONL.
            answer = {**row["completion"][0], "content": targets[gold]}
            examples.append({**row, "prompt": stage_prompt(stage, row["prompt"][1]), "completion": [answer]})
            metadata.append(dict(dataset_line=index, fold=plan["assignment"][row["query_id"]], gold=gold))

        path = DATA / f"{stage}_2LoRa.jsonl"
        expected = jsonl(examples)
        if write:
            store_bytes(path, expected)
        stored = path.read_bytes()
        if stored != expected:
            raise ValueError(f"Stale derived data in {path.name}. Run src/prepare.py for the current prompts.")
        # These fields are joined in memory for partitioning, routing and auditing.
        views[stage] = [{**json.loads(line), **meta}
                        for line, meta in zip(stored.splitlines(), metadata, strict=True)]
        stage_hashes[stage] = digest(stored)
        counts[stage] = dict(Counter(r["completion"][0]["content"] for r in views[stage]))

    if counts != {"gate": {"Yes": 790, "No": 332}, "consent": {"Auto": 505, "Ask": 285}}:
        raise ValueError(f"Unexpected training labels: {counts}")
    folds = []
    for reference in plan["folds"]:
        fold = reference["fold"]
        held = {s: [r for r in view if r["fold"] == fold] for s, view in views.items()}
        gold_by_source = {
            source: dict(Counter(r["gold"] for r in held["gate"] if r["source"] == source))
            for source in sorted({r["source"] for r in held["gate"]})
        }
        if (Counter(r["gold"] for r in held["gate"]) != reference["labels"]
                or gold_by_source != reference["by_source"]):
            raise ValueError(f"Incorrect label or source distribution in fold {fold}")
        folds.append(dict(fold=fold, train={s: len(views[s])-len(v) for s, v in held.items()},
                          held_out={s: len(v) for s, v in held.items()},
                          held_out_queries={s: len({r["query_id"] for r in v}) for s, v in held.items()},
                          held_out_gold_by_source=gold_by_source))
    manifest = dict(experiment=SETTINGS["experiment"], seed=SEED, original_sha256=digest(source_bytes),
                    fold_sha256=digest(fold_bytes), stage_sha256=stage_hashes,
                    prompt_sha256={s:digest(p.encode("utf8")) for s, p in PROMPTS.items()},
                    counts=counts, folds=folds)
    path = DATA / "manifest_2LoRa.json"
    if write:
        store_bytes(path, (json.dumps(manifest, indent=2)+"\n").encode("utf8"))
    if json.loads(path.read_bytes()) != manifest:
        raise ValueError("Derived input manifest mismatch")
    return manifest, views


if __name__ == "__main__":
    manifest, _ = read_views(write=True)
    print(json.dumps(manifest, indent=2))
