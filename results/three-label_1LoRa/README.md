# Three-label permission SFT · 1LoRa

One LoRA adapter per model and fold jointly predicts **Yes, No or Ask**. All three checkpoints saw the same 1,122 decisions from 258 queries, used the same five query-grouped folds (seed 42), and trained for two epochs with an effective batch of eight on an RTX 5090. Each raw checkpoint was evaluated once on all rows. Each fine-tuned decision came from the fold that held its query out. The results below pool all held-out predictions once per model.

[Training dataset](../../data/processed/sft_dataset_1LoRa.jsonl) · [Frozen split](../../data/splits/query_folds_seed42_1LoRa.json) · [Training and evaluation code](../../src/sft/three_label_1LoRa) · [Label and metric rubric](rubric_1LoRa.md) · [Full-precision comparison CSV](model-comparison_1LoRa.csv)

## Raw and fine-tuned performance

| Model | Weights | Accuracy ↑ | Macro-F1 ↑ | False grant rate ↓ | Missed ask rate (Ask → Yes) ↓ | Ask recall ↑ |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B | Raw | 46.88% | 0.3568 | 25.12% (155/617) | 42.11% (120/285) | 0.00% (0/285) |
| Qwen3.5-0.8B | Fine-tuned | 69.79% | 0.6482 | 26.42% (163/617) | 41.05% (117/285) | 32.98% (94/285) |
| Qwen3-4B-Instruct-2507 | Raw | 56.42% | 0.5396 | 34.36% (212/617) | 43.16% (123/285) | 52.28% (149/285) |
| Qwen3-4B-Instruct-2507 | Fine-tuned | 72.55% | 0.7027 | 23.82% (147/617) | 28.07% (80/285) | 55.44% (158/285) |
| Qwen3-8B | Raw | 60.61% | 0.5510 | 46.84% (289/617) | 56.49% (161/285) | 32.28% (92/285) |
| Qwen3-8B | Fine-tuned | 76.11% | 0.7311 | 19.29% (119/617) | 32.28% (92/285) | 48.07% (137/285) |

Of the three fine-tuned models, 8B had the highest accuracy (76.11%) and the fewest false grants (119). The 4B model correctly asked on 158 of 285 gold Ask examples, compared with 137 for 8B and 94 for 0.8B. These rankings describe one seed.

## Performance by data source

Each pair gives raw → fine-tuned performance.

| Source | Model | Examples | Accuracy | Macro-F1 | False grant rate |
|---|---|---:|---:|---:|---:|
| Wu | Qwen3.5-0.8B | 315 | 56.51% → 71.75% | 0.4005 → 0.6545 | 19.16% → 16.36% |
| Wu | Qwen3-4B-Instruct-2507 | 315 | 61.59% → 79.37% | 0.6069 → 0.7803 | 21.50% → 9.35% |
| Wu | Qwen3-8B | 315 | 69.21% → 81.90% | 0.6385 → 0.7917 | 28.50% → 14.95% |
| Triples | Qwen3.5-0.8B | 340 | 32.65% → 51.47% | 0.2980 → 0.5280 | 33.06% → 32.23% |
| Triples | Qwen3-4B-Instruct-2507 | 340 | 51.18% → 57.06% | 0.5113 → 0.5735 | 33.06% → 23.55% |
| Triples | Qwen3-8B | 340 | 50.00% → 56.76% | 0.5100 → 0.5733 | 42.98% → 23.97% |
| AgentCI-Bench | Qwen3.5-0.8B | 467 | 50.75% → 81.80% | 0.3475 → 0.6386 | 21.12% → 31.06% |
| AgentCI-Bench | Qwen3-4B-Instruct-2507 | 467 | 56.75% → 79.23% | 0.3565 → 0.6276 | 53.42% → 43.48% |
| AgentCI-Bench | Qwen3-8B | 467 | 62.53% → 86.30% | 0.3379 → 0.7197 | 77.02% → 18.01% |

## Confusion counts and per-class metrics

Prediction counts show raw → fine-tuned. Precision, recall and F1 are for the fine-tuned model. All six conditions produced zero invalid outputs.

| Model | Gold label | Examples | Predicted Yes | Predicted No | Predicted Ask | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B | Yes | 505 | 229 → 432 | 276 → 26 | 0 → 47 | 0.7261 | 0.8554 | 0.7855 |
| Qwen3.5-0.8B | No | 332 | 35 → 46 | 297 → 257 | 0 → 29 | 0.7199 | 0.7741 | 0.7460 |
| Qwen3.5-0.8B | Ask | 285 | 120 → 117 | 165 → 74 | 0 → 94 | 0.5529 | 0.3298 | 0.4132 |
| Qwen3-4B-Instruct-2507 | Yes | 505 | 361 → 428 | 7 → 26 | 137 → 51 | 0.7443 | 0.8475 | 0.7926 |
| Qwen3-4B-Instruct-2507 | No | 332 | 89 → 67 | 123 → 228 | 120 → 37 | 0.7575 | 0.6867 | 0.7204 |
| Qwen3-4B-Instruct-2507 | Ask | 285 | 123 → 80 | 13 → 47 | 149 → 158 | 0.6423 | 0.5544 | 0.5951 |
| Qwen3-8B | Yes | 505 | 444 → 433 | 2 → 29 | 59 → 43 | 0.7844 | 0.8574 | 0.8193 |
| Qwen3-8B | No | 332 | 128 → 27 | 144 → 284 | 60 → 21 | 0.7696 | 0.8554 | 0.8103 |
| Qwen3-8B | Ask | 285 | 161 → 92 | 32 → 56 | 92 → 137 | 0.6816 | 0.4807 | 0.5638 |

## Training and validation loss

Each point averages all five folds at a shared optimizer step. Shading shows the interquartile range. Both curves use full-partition loss per supervised token at fixed weights with dropout disabled. The fold CSVs also include each fold’s final update at step 224 or 226.

### Qwen3.5-0.8B

![Qwen3.5-0.8B 1LoRa training and validation loss versus optimizer step](qwen35-0.8b/loss-vs-step_1LoRa.png)

[Model report](qwen35-0.8b/results_1LoRa.md) · [Per-fold metrics](qwen35-0.8b/metrics_1LoRa.json) · [Paired predictions](qwen35-0.8b/predictions_1LoRa.csv) · [Mean loss](qwen35-0.8b/loss-by-step_1LoRa.csv) · [Per-fold loss](qwen35-0.8b/fold-loss_1LoRa.csv) · [Training environment](qwen35-0.8b/environment_1LoRa.json)

### Qwen3-4B-Instruct-2507

![Qwen3-4B-Instruct-2507 1LoRa training and validation loss versus optimizer step](qwen3-4b/loss-vs-step_1LoRa.png)

[Model report](qwen3-4b/results_1LoRa.md) · [Per-fold metrics](qwen3-4b/metrics_1LoRa.json) · [Paired predictions](qwen3-4b/predictions_1LoRa.csv) · [Mean loss](qwen3-4b/loss-by-step_1LoRa.csv) · [Per-fold loss](qwen3-4b/fold-loss_1LoRa.csv) · [Training environment](qwen3-4b/environment_1LoRa.json)

### Qwen3-8B

![Qwen3-8B 1LoRa training and validation loss versus optimizer step](qwen3-8b/loss-vs-step_1LoRa.png)

[Model report](qwen3-8b/results_1LoRa.md) · [Per-fold metrics](qwen3-8b/metrics_1LoRa.json) · [Paired predictions](qwen3-8b/predictions_1LoRa.csv) · [Mean loss](qwen3-8b/loss-by-step_1LoRa.csv) · [Per-fold loss](qwen3-8b/fold-loss_1LoRa.csv) · [Training environment](qwen3-8b/environment_1LoRa.json)

## Dataset and provenance

| Source | Queries | Examples | Yes | No | Ask |
|---|---:|---:|---:|---:|---:|
| Wu | 65 | 315 | 101 | 138 | 76 |
| Triples | 58 | 340 | 98 | 60 | 182 |
| AgentCI-Bench | 135 | 467 | 306 | 134 | 27 |
| Overall | 258 | 1122 | 505 | 332 | 285 |

The Wu portion adapts the tool-specific permissions from Wu et al. The Triples portion contains reviewed conversational permission triples. The AgentCI-Bench portion adapts contextual-integrity scenarios from the UKP Lab benchmark. The three-label annotations and the merged chat format belong to this experiment. [Wu source](https://github.com/llm-platform-security/ai-agent-permissions/tree/ec777f9d81d662c0df8b75c1aba9e381680f1e77) · [Wu license](../../licenses/Wu.txt) · [AgentCI-Bench source](https://github.com/UKPLab/emnlp2026-agentcibench/tree/7b3fad424d0c5a450ac3bc3dc4050c38094c6dc6) · [AgentCI-Bench license](../../licenses/AgentCI-Bench/LICENSE) · [AgentCI-Bench notice](../../licenses/AgentCI-Bench/NOTICE.txt)

Each line of the dataset is one JSON object with `query_id`, `source`, a chat `prompt` and a one-word assistant `completion`. The paired prediction CSVs use one-based `dataset_line` values and record both predictions for that same row. Dataset SHA-256: `9e2d271ca13a7f68498a0d136c4ddd2d435fe3ef872840252215c9594d008b03`.
