"""Summarize the two model-specific evaluations and verify their execution order."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("qwen35-0.8b", "qwen3-8b")
SYSTEMS = {"raw_direct":"Raw, direct", "raw_cascade":"Raw, two stages",
           "single":"1LoRA, direct", "dual":"2LoRA, two stages"}


def main():
    lines = ["# Two-stage permission decisions on Qwen3.5-0.8B and Qwen3-8B", "",
             "Each row covers the same 1,122 decisions from 258 query groups. Each fine-tuned decision "
             "was predicted by adapters fitted on the other four folds of the archived seed-42 partition.", "",
             "| Model | System | Accuracy | Macro-F1 | False grants / 617 | Ask → Yes / 285 | Ask recall |",
             "|---|---|---:|---:|---:|---:|---:|"]
    times = []
    criteria = []
    for key in MODELS:
        folder = ROOT/"results"/key/"seed-42"
        metrics = json.loads((folder/"metrics_2LoRa.json").read_bytes())
        model = metrics["model"].split("/")[-1]
        for code, label in SYSTEMS.items():
            m = metrics["summary"][code]["Overall"]
            lines.append(f"| {model} | {label} | {m['accuracy']:.2%} | {m['macro_f1']:.4f} | "
                         f"{m['false_grants']} ({m['false_grant_rate']:.2%}) | "
                         f"{m['missed_asks']} ({m['missed_ask_rate']:.2%}) | {m['classes']['Ask']['recall']:.2%} |")
        clock = folder/"timing_2LoRa.json"
        if not clock.exists():
            run = ROOT/"runs"/key/"seed-42"
            timing = {k:(run/(k+".utc")).read_text().strip() for k in ("started","completed")}
            clock.write_text(json.dumps(timing, indent=2)+"\n", encoding="utf8")
        times.append(json.loads(clock.read_bytes()))
        criteria.append((model,metrics["criteria"]))
    if not (times[0]["started"] <= times[0]["completed"] <= times[1]["started"] <= times[1]["completed"]):
        raise ValueError("The two model runs overlap or are out of order")
    lines += ["", "## Comparison with the same model's 1LoRA", "",
              "| Model | Ask recall improves by at least 5 pp | False grant rate stays at or below 1LoRA | Macro-F1 stays at or above 1LoRA |", "|---|---|---|---|"]
    for model, checks in criteria:
        outcomes = ["Met" if checks[k] else "Not met" for k in ("Ask recall improves by at least 5 percentage points","False grant rate does not increase","Macro-F1 is at least as high")]
        lines.append("| "+model+" | "+" | ".join(outcomes)+" |")
    lines += ["", "## Server execution order", "", "| Model | Started (UTC) | Report complete (UTC) | Outputs |", "|---|---|---|---|"]
    for key,t in zip(MODELS,times,strict=True):
        lines.append(f"| {key} | {t['started']} | {t['completed']} | [Report]({key}/seed-42/results_2LoRa.md) · "
                     f"[Loss figure]({key}/seed-42/loss-vs-step_2LoRa.png) · [Rubric](../rubrics/{key}.md) |")
    (ROOT/"results/comparison.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
