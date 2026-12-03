"""Freeze five query-disjoint folds balancing source and class counts."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import random

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/sft_dataset_1LoRa.jsonl"
ARCHIVED_PLAN = ROOT / "data/query_folds_seed42_1LoRa.json"
LABELS = ("Yes", "No", "Ask")


def plan_path(seed):
    return ROOT / "runs" / f"seed-{seed}" / "plan.json"


def run_directory(model, seed):
    if model == "4b":
        return ROOT / "qwen3_4b_1LoRA" / "runs" / f"seed-{seed}"
    folder = {"8b": "qwen3-8b", "0.8b": "qwen35-0.8b"}[model]
    return ROOT / "qwen_08b_8b_1LoRA" / "runs" / folder / f"seed-{seed}"


def dataset():
    data = DATA.read_bytes()
    if hashlib.sha256(data).hexdigest() != json.loads(ARCHIVED_PLAN.read_bytes())["sha256"]:
        raise ValueError("The dataset differs from the archived 1LoRa training data")
    return [json.loads(line) for line in data.splitlines()]


def label(row):
    return row["completion"][0]["content"]


def make_plan(rows, seed):
    groups = defaultdict(list)
    texts = {}
    ids = {}
    for row in rows:
        qid = row["query_id"]
        task = " ".join(row["prompt"][-1]["content"].rsplit("\ntool: ", 1)[0].casefold().split())
        if texts.setdefault(task, qid) != qid or ids.setdefault(qid, task) != task:
            raise ValueError("Inconsistent query grouping")
        if label(row) not in LABELS:
            raise ValueError("Unknown label")
        groups[qid].append(row)
    rng = random.Random(seed)
    assignment = {}
    for source in sorted({r["source"] for r in rows}):
        counts = {qid: Counter(label(r) for r in batch) for qid, batch in groups.items()
                  if batch[0]["source"] == source}
        target = Counter()
        for c in counts.values():
            target.update(c)
        def cost(c, n):
            return sum(((c[k]-target[k]/5)/max(1,target[k]/5))**2 for k in LABELS) + (
                (n-len(counts)/5)/(len(counts)/5))**2
        best = float("inf")
        for trial in range(80):
            order = list(counts)
            rng.shuffle(order)
            if trial % 2 == 0:
                order.sort(key=lambda q: -sum(counts[q].values()))
            totals = [Counter() for _ in range(5)]
            sizes = [0]*5
            candidate = {}
            for q in order:
                i = min(rng.sample(range(5), 5), key=lambda j:
                        cost(totals[j]+counts[q], sizes[j]+1)-cost(totals[j], sizes[j]))
                totals[i].update(counts[q])
                sizes[i] += 1
                candidate[q] = i+1
            score = sum(cost(c,n) for c,n in zip(totals,sizes))
            if score < best:
                best, winner = score, candidate
        assignment.update(winner)
    summary = []
    for fold in range(1,6):
        held = [r for r in rows if assignment[r["query_id"]] == fold]
        by_source = {s: dict(Counter(label(r) for r in held if r["source"]==s))
                     for s in sorted({r["source"] for r in rows})}
        summary.append(dict(fold=fold, rows=len(held), queries=len({r["query_id"] for r in held}),
                            labels=dict(Counter(map(label,held))), by_source=by_source))
    return dict(seed=seed, sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
                assignment=assignment, folds=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    dest = plan_path(args.seed)
    dest.parent.mkdir(parents=True, exist_ok=True)
    plan = make_plan(dataset(), args.seed)
    if dest.exists() and json.loads(dest.read_bytes()) != plan:
        raise ValueError("Existing experiment uses different data or folds")
    if args.seed == 42 and plan != json.loads(ARCHIVED_PLAN.read_bytes()):
        raise ValueError("Seed 42 did not reproduce the archived query folds")
    dest.write_bytes((json.dumps(plan, indent=2)+"\n").encode("utf8"))
    print(json.dumps(plan["folds"], indent=2))
