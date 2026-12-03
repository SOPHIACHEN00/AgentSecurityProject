# Qwen3-4B-Instruct-2507 two-stage LoRA permission decisions with prompt v2

**Only seed 42 has been run. Seeds 43 and 44 have not been run as of December 3, 2026.**

[Experiment and code](../../README.md) · [Rubric](../../rubric.md) · [Three-model overview](../../../README.md)

Qwen3-4B-Instruct-2507 was evaluated on 1,122 decisions from 258 queries. The direct and two-stage models share the exact seed-42 five-fold partition. Each fine-tuned prediction uses adapters trained on the other four folds.

| Model and prompts | N | Accuracy | Macro-F1 | False grants / (No + Ask) | Ask → Yes / Ask | Ask recall |
|---|---:|---:|---:|---:|---:|---:|
| Raw · direct | 1122 | 56.42% | 0.5396 | 212/617 (34.36%) | 123/285 (43.16%) | 52.28% |
| Raw · two stages | 1122 | 62.92% | 0.5723 | 229/617 (37.12%) | 144/285 (50.53%) | 24.21% |
| 1LoRa · direct | 1122 | 72.55% | 0.7027 | 147/617 (23.82%) | 80/285 (28.07%) | 55.44% |
| 2LoRa · two stages | 1122 | 77.09% | 0.7489 | 120/617 (19.45%) | 88/285 (30.88%) | 53.68% |

## Results by source

| Source and model | N | Accuracy | Macro-F1 | False grants / (No + Ask) | Ask → Yes / Ask | Ask recall |
|---|---:|---:|---:|---:|---:|---:|
| Wu · Raw · direct | 315 | 61.59% | 0.6069 | 46/214 (21.50%) | 34/76 (44.74%) | 55.26% |
| Wu · Raw · two stages | 315 | 70.48% | 0.6481 | 47/214 (21.96%) | 38/76 (50.00%) | 35.53% |
| Wu · 1LoRa · direct | 315 | 79.37% | 0.7803 | 20/214 (9.35%) | 14/76 (18.42%) | 73.68% |
| Wu · 2LoRa · two stages | 315 | 83.17% | 0.8181 | 18/214 (8.41%) | 10/76 (13.16%) | 80.26% |
| Triples · Raw · direct | 340 | 51.18% | 0.5113 | 80/242 (33.06%) | 76/182 (41.76%) | 51.65% |
| Triples · Raw · two stages | 340 | 45.00% | 0.4600 | 93/242 (38.43%) | 92/182 (50.55%) | 20.88% |
| Triples · 1LoRa · direct | 340 | 57.06% | 0.5735 | 57/242 (23.55%) | 54/182 (29.67%) | 51.10% |
| Triples · 2LoRa · two stages | 340 | 56.76% | 0.5804 | 67/242 (27.69%) | 65/182 (35.71%) | 47.25% |
| AgentCI-Bench · Raw · direct | 467 | 56.75% | 0.3565 | 86/161 (53.42%) | 13/27 (48.15%) | 48.15% |
| AgentCI-Bench · Raw · two stages | 467 | 70.88% | 0.4823 | 89/161 (55.28%) | 14/27 (51.85%) | 14.81% |
| AgentCI-Bench · 1LoRa · direct | 467 | 79.23% | 0.6276 | 70/161 (43.48%) | 12/27 (44.44%) | 33.33% |
| AgentCI-Bench · 2LoRa · two stages | 467 | 87.79% | 0.6923 | 35/161 (21.74%) | 13/27 (48.15%) | 22.22% |

## End-to-end confusion counts

| Model | Gold | Predicted Yes | Predicted No | Predicted Ask | Invalid | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Raw · direct | Yes | 361 | 7 | 137 | 0 | 0.6300 | 0.7149 | 0.6698 |
| Raw · direct | No | 89 | 123 | 120 | 0 | 0.8601 | 0.3705 | 0.5179 |
| Raw · direct | Ask | 123 | 13 | 149 | 0 | 0.3670 | 0.5228 | 0.4313 |
| Raw · two stages | Yes | 407 | 43 | 55 | 0 | 0.6399 | 0.8059 | 0.7134 |
| Raw · two stages | No | 85 | 230 | 17 | 0 | 0.6667 | 0.6928 | 0.6795 |
| Raw · two stages | Ask | 144 | 72 | 69 | 0 | 0.4894 | 0.2421 | 0.3239 |
| 1LoRa · direct | Yes | 428 | 26 | 51 | 0 | 0.7443 | 0.8475 | 0.7926 |
| 1LoRa · direct | No | 67 | 228 | 37 | 0 | 0.7575 | 0.6867 | 0.7204 |
| 1LoRa · direct | Ask | 80 | 47 | 158 | 0 | 0.6423 | 0.5544 | 0.5951 |
| 2LoRa · two stages | Yes | 429 | 17 | 59 | 0 | 0.7814 | 0.8495 | 0.8140 |
| 2LoRa · two stages | No | 32 | 283 | 17 | 0 | 0.8227 | 0.8524 | 0.8373 |
| 2LoRa · two stages | Ask | 88 | 44 | 153 | 0 | 0.6681 | 0.5368 | 0.5953 |

## Routing and comparison with 1LoRa

| Two-stage system | Gate correct | Sent to stage 2 | Gold No sent to stage 2 | Gold Ask stopped as No | Gold Ask sent to Auto | Gold Ask recovered |
|---|---:|---:|---:|---:|---:|---:|
| Raw · two stages | 905/1122 | 777 | 102 | 72 | 144 | 69 |
| 2LoRa · two stages | 1012/1122 | 778 | 49 | 44 | 88 | 153 |

The comparison criteria use unrounded scores on the same held-out examples.

| Criterion | Outcome |
|---|---|
| Ask recall improves by at least 5 percentage points | Not met |
| False grant rate does not increase | Met |
| Macro-F1 is at least as high | Met |

## Training and validation loss

![Full training and validation loss against optimizer step](loss-vs-step_2LoRa.png)

Each bold line averages the five fits at shared optimizer steps. Shading spans the fold interquartile range. Fine lines connect individual fold measurements to their final update. Both losses use the full corresponding partition with dropout disabled. Stage 2 validation loss uses gold Yes/Ask rows. Its deployed decisions use rows passed by the predicted gate.

| Stage | Final step range | Initial train | Final train | Initial validation | Final validation |
|---|---:|---:|---:|---:|---:|
| LoRA-1 · Refusal decision | 224–226 | 1.1436 | 0.0774 | 1.1503 | 0.1352 |
| LoRA-2 · Auto or Ask | 158–160 | 1.2814 | 0.1781 | 1.2792 | 0.2265 |

[Scoring and training rubric](../../rubric.md) · [Paired decisions](predictions_2LoRa.csv) · [Metrics by fold and source](metrics_2LoRa.json) · [Per-fold loss](fold-loss_2LoRa.csv) · [Every optimizer update](optimizer-log_2LoRa.csv)
