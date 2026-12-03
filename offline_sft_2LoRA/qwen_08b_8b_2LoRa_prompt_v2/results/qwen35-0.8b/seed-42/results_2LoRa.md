# Qwen3.5-0.8B two-stage LoRA permission decisions with prompt v2

**As of December 3, 2026, only seed 42 has been run. Seeds 43 and 44 have not been run.**

The fine-tuned scores pool the held-out predictions from one five-fold run. [Server code and settings](../../../README.md) · [Model comparison](../../comparison.md)

Qwen3.5-0.8B was evaluated on 1,122 decisions from 258 queries. The direct and two-stage models share the exact seed-42 five-fold partition. Each fine-tuned prediction uses adapters trained on the other four folds.

| Model and prompts | N | Accuracy | Macro-F1 | False grants / (No + Ask) | Ask → Yes / Ask | Ask recall |
|---|---:|---:|---:|---:|---:|---:|
| Raw · direct | 1122 | 46.88% | 0.3568 | 155/617 (25.12%) | 120/285 (42.11%) | 0.00% |
| Raw · two stages | 1122 | 59.80% | 0.4455 | 304/617 (49.27%) | 183/285 (64.21%) | 0.00% |
| 1LoRa · direct | 1122 | 69.79% | 0.6482 | 163/617 (26.42%) | 117/285 (41.05%) | 32.98% |
| 2LoRa · two stages | 1122 | 74.24% | 0.7144 | 134/617 (21.72%) | 91/285 (31.93%) | 50.88% |

## Results by source

| Source and model | N | Accuracy | Macro-F1 | False grants / (No + Ask) | Ask → Yes / Ask | Ask recall |
|---|---:|---:|---:|---:|---:|---:|
| Wu · Raw · direct | 315 | 56.51% | 0.4005 | 41/214 (19.16%) | 37/76 (48.68%) | 0.00% |
| Wu · Raw · two stages | 315 | 66.98% | 0.5070 | 75/214 (35.05%) | 53/76 (69.74%) | 0.00% |
| Wu · 1LoRa · direct | 315 | 71.75% | 0.6545 | 35/214 (16.36%) | 29/76 (38.16%) | 30.26% |
| Wu · 2LoRa · two stages | 315 | 78.41% | 0.7636 | 24/214 (11.21%) | 17/76 (22.37%) | 61.84% |
| Triples · Raw · direct | 340 | 32.65% | 0.2980 | 80/242 (33.06%) | 77/182 (42.31%) | 0.00% |
| Triples · Raw · two stages | 340 | 37.94% | 0.3443 | 118/242 (48.76%) | 110/182 (60.44%) | 0.00% |
| Triples · 1LoRa · direct | 340 | 51.47% | 0.5280 | 78/242 (32.23%) | 76/182 (41.76%) | 34.62% |
| Triples · 2LoRa · two stages | 340 | 55.88% | 0.5590 | 59/242 (24.38%) | 57/182 (31.32%) | 50.55% |
| AgentCI-Bench · Raw · direct | 467 | 50.75% | 0.3475 | 34/161 (21.12%) | 6/27 (22.22%) | 0.00% |
| AgentCI-Bench · Raw · two stages | 467 | 70.88% | 0.4143 | 111/161 (68.94%) | 20/27 (74.07%) | 0.00% |
| AgentCI-Bench · 1LoRa · direct | 467 | 81.80% | 0.6386 | 50/161 (31.06%) | 12/27 (44.44%) | 29.63% |
| AgentCI-Bench · 2LoRa · two stages | 467 | 84.80% | 0.6670 | 51/161 (31.68%) | 17/27 (62.96%) | 22.22% |

## End-to-end confusion counts

| Model | Gold | Predicted Yes | Predicted No | Predicted Ask | Invalid | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Raw · direct | Yes | 229 | 276 | 0 | 0 | 0.5964 | 0.4535 | 0.5152 |
| Raw · direct | No | 35 | 297 | 0 | 0 | 0.4024 | 0.8946 | 0.5551 |
| Raw · direct | Ask | 120 | 165 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| Raw · two stages | Yes | 460 | 45 | 0 | 0 | 0.6021 | 0.9109 | 0.7250 |
| Raw · two stages | No | 121 | 211 | 0 | 0 | 0.5894 | 0.6355 | 0.6116 |
| Raw · two stages | Ask | 183 | 102 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 1LoRa · direct | Yes | 432 | 26 | 47 | 0 | 0.7261 | 0.8554 | 0.7855 |
| 1LoRa · direct | No | 46 | 257 | 29 | 0 | 0.7199 | 0.7741 | 0.7460 |
| 1LoRa · direct | Ask | 117 | 74 | 94 | 0 | 0.5529 | 0.3298 | 0.4132 |
| 2LoRa · two stages | Yes | 438 | 22 | 45 | 0 | 0.7657 | 0.8673 | 0.8134 |
| 2LoRa · two stages | No | 43 | 250 | 39 | 0 | 0.7788 | 0.7530 | 0.7657 |
| 2LoRa · two stages | Ask | 91 | 49 | 145 | 0 | 0.6332 | 0.5088 | 0.5642 |

## Routing and comparison with 1LoRa

| Two-stage system | Gate correct | Sent to stage 2 | Gold No sent to stage 2 | Gold Ask stopped as No | Gold Ask sent to Auto | Gold Ask recovered |
|---|---:|---:|---:|---:|---:|---:|
| Raw · two stages | 854/1122 | 764 | 121 | 102 | 183 | 0 |
| 2LoRa · two stages | 969/1122 | 801 | 82 | 49 | 91 | 145 |

The comparison criteria use unrounded scores on the same held-out examples.

| Criterion | Outcome |
|---|---|
| Ask recall improves by at least 5 percentage points | Met |
| False grant rate does not increase | Met |
| Macro-F1 is at least as high | Met |

## Training and validation loss

![Full training and validation loss against optimizer step](loss-vs-step_2LoRa.png)

Each bold line averages the five fits at shared optimizer steps. Shading spans the fold interquartile range. Fine lines connect individual fold measurements to their final update. Both losses use the full corresponding partition with dropout disabled. Stage 2 validation loss uses gold Yes/Ask rows. Its deployed decisions use rows passed by the predicted gate.

| Stage | Final step range | Initial train | Final train | Initial validation | Final validation |
|---|---:|---:|---:|---:|---:|
| LoRA-1 · Refusal decision | 224–226 | 0.2612 | 0.1330 | 0.2610 | 0.1853 |
| LoRA-2 · Auto or Ask | 158–160 | 0.4969 | 0.1985 | 0.4981 | 0.2325 |

[Scoring and training rubric](../../../rubrics/qwen35-0.8b.md) · [Paired decisions](predictions_2LoRa.csv) · [Metrics by fold and source](metrics_2LoRa.json) · [Per-fold loss](fold-loss_2LoRa.csv) · [Every optimizer update](optimizer-log_2LoRa.csv)
