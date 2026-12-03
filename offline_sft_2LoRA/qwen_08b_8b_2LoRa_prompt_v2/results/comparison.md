# Two-stage permission decisions on Qwen3.5-0.8B and Qwen3-8B

**As of December 3, 2026, only seed 42 has been run. Seeds 43 and 44 have not been run.**

The fine-tuned scores pool the held-out predictions from one five-fold run per model.

Each row covers the same 1,122 decisions from 258 query groups. Each fine-tuned decision was predicted by adapters fitted on the other four folds of the archived seed-42 partition.

| Model | System | Accuracy | Macro-F1 | False grants / 617 | Ask → Yes / 285 | Ask recall |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B | Raw, direct | 46.88% | 0.3568 | 155 (25.12%) | 120 (42.11%) | 0.00% |
| Qwen3.5-0.8B | Raw, two stages | 59.80% | 0.4455 | 304 (49.27%) | 183 (64.21%) | 0.00% |
| Qwen3.5-0.8B | 1LoRA, direct | 69.79% | 0.6482 | 163 (26.42%) | 117 (41.05%) | 32.98% |
| Qwen3.5-0.8B | 2LoRA, two stages | 74.24% | 0.7144 | 134 (21.72%) | 91 (31.93%) | 50.88% |
| Qwen3-8B | Raw, direct | 60.61% | 0.5510 | 289 (46.84%) | 161 (56.49%) | 32.28% |
| Qwen3-8B | Raw, two stages | 62.66% | 0.6027 | 194 (31.44%) | 94 (32.98%) | 47.37% |
| Qwen3-8B | 1LoRA, direct | 76.11% | 0.7311 | 119 (19.29%) | 92 (32.28%) | 48.07% |
| Qwen3-8B | 2LoRA, two stages | 76.02% | 0.7319 | 132 (21.39%) | 96 (33.68%) | 49.12% |

## Comparison with the same model's 1LoRA

| Model | Ask recall improves by at least 5 pp | False grant rate stays at or below 1LoRA | Macro-F1 stays at or above 1LoRA |
|---|---|---|---|
| Qwen3.5-0.8B | Met | Met | Met |
| Qwen3-8B | Not met | Not met | Met |

## Server execution order

| Model | Started (UTC) | Report complete (UTC) | Outputs |
|---|---|---|---|
| qwen35-0.8b | 2026-12-03T00:49:24Z | 2026-12-03T00:59:30Z | [Report](qwen35-0.8b/seed-42/results_2LoRa.md) · [Loss figure](qwen35-0.8b/seed-42/loss-vs-step_2LoRa.png) · [Rubric](../rubrics/qwen35-0.8b.md) |
| qwen3-8b | 2026-12-03T00:59:30Z | 2026-12-03T01:50:15Z | [Report](qwen3-8b/seed-42/results_2LoRa.md) · [Loss figure](qwen3-8b/seed-42/loss-vs-step_2LoRa.png) · [Rubric](../rubrics/qwen3-8b.md) |
