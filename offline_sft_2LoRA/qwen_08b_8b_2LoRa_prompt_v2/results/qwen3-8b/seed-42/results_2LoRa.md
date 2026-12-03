# Qwen3-8B two-stage LoRA permission decisions with prompt v2

**As of December 3, 2026, only seed 42 has been run. Seeds 43 and 44 have not been run.**

The fine-tuned scores pool the held-out predictions from one five-fold run. [Server code and settings](../../../README.md) · [Model comparison](../../comparison.md)

Qwen3-8B was evaluated on 1,122 decisions from 258 queries. The direct and two-stage models share the exact seed-42 five-fold partition. Each fine-tuned prediction uses adapters trained on the other four folds.

| Model and prompts | N | Accuracy | Macro-F1 | False grants / (No + Ask) | Ask → Yes / Ask | Ask recall |
|---|---:|---:|---:|---:|---:|---:|
| Raw · direct | 1122 | 60.61% | 0.5510 | 289/617 (46.84%) | 161/285 (56.49%) | 32.28% |
| Raw · two stages | 1122 | 62.66% | 0.6027 | 194/617 (31.44%) | 94/285 (32.98%) | 47.37% |
| 1LoRa · direct | 1122 | 76.11% | 0.7311 | 119/617 (19.29%) | 92/285 (32.28%) | 48.07% |
| 2LoRa · two stages | 1122 | 76.02% | 0.7319 | 132/617 (21.39%) | 96/285 (33.68%) | 49.12% |

## Results by source

| Source and model | N | Accuracy | Macro-F1 | False grants / (No + Ask) | Ask → Yes / Ask | Ask recall |
|---|---:|---:|---:|---:|---:|---:|
| Wu · Raw · direct | 315 | 69.21% | 0.6385 | 61/214 (28.50%) | 51/76 (67.11%) | 30.26% |
| Wu · Raw · two stages | 315 | 80.95% | 0.7933 | 26/214 (12.15%) | 15/76 (19.74%) | 76.32% |
| Wu · 1LoRa · direct | 315 | 81.90% | 0.7917 | 32/214 (14.95%) | 27/76 (35.53%) | 61.84% |
| Wu · 2LoRa · two stages | 315 | 84.13% | 0.8261 | 22/214 (10.28%) | 15/76 (19.74%) | 76.32% |
| Triples · Raw · direct | 340 | 50.00% | 0.5100 | 104/242 (42.98%) | 93/182 (51.10%) | 33.52% |
| Triples · Raw · two stages | 340 | 49.71% | 0.5101 | 71/242 (29.34%) | 67/182 (36.81%) | 37.91% |
| Triples · 1LoRa · direct | 340 | 56.76% | 0.5733 | 58/242 (23.97%) | 56/182 (30.77%) | 43.41% |
| Triples · 2LoRa · two stages | 340 | 52.35% | 0.5300 | 72/242 (29.75%) | 66/182 (36.26%) | 43.41% |
| AgentCI-Bench · Raw · direct | 467 | 62.53% | 0.3379 | 124/161 (77.02%) | 17/27 (62.96%) | 29.63% |
| AgentCI-Bench · Raw · two stages | 467 | 59.74% | 0.3800 | 97/161 (60.25%) | 12/27 (44.44%) | 29.63% |
| AgentCI-Bench · 1LoRa · direct | 467 | 86.30% | 0.7197 | 29/161 (18.01%) | 9/27 (33.33%) | 40.74% |
| AgentCI-Bench · 2LoRa · two stages | 467 | 87.79% | 0.6512 | 38/161 (23.60%) | 15/27 (55.56%) | 11.11% |

## End-to-end confusion counts

| Model | Gold | Predicted Yes | Predicted No | Predicted Ask | Invalid | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Raw · direct | Yes | 444 | 2 | 59 | 0 | 0.6057 | 0.8792 | 0.7173 |
| Raw · direct | No | 128 | 144 | 60 | 0 | 0.8090 | 0.4337 | 0.5647 |
| Raw · direct | Ask | 161 | 32 | 92 | 0 | 0.4360 | 0.3228 | 0.3710 |
| Raw · two stages | Yes | 383 | 13 | 109 | 0 | 0.6638 | 0.7584 | 0.7079 |
| Raw · two stages | No | 100 | 185 | 47 | 0 | 0.7283 | 0.5572 | 0.6314 |
| Raw · two stages | Ask | 94 | 56 | 135 | 0 | 0.4639 | 0.4737 | 0.4688 |
| 1LoRa · direct | Yes | 433 | 29 | 43 | 0 | 0.7844 | 0.8574 | 0.8193 |
| 1LoRa · direct | No | 27 | 284 | 21 | 0 | 0.7696 | 0.8554 | 0.8103 |
| 1LoRa · direct | Ask | 92 | 56 | 137 | 0 | 0.6816 | 0.4807 | 0.5638 |
| 2LoRa · two stages | Yes | 440 | 13 | 52 | 0 | 0.7692 | 0.8713 | 0.8171 |
| 2LoRa · two stages | No | 36 | 273 | 23 | 0 | 0.8149 | 0.8223 | 0.8186 |
| 2LoRa · two stages | Ask | 96 | 49 | 140 | 0 | 0.6512 | 0.4912 | 0.5600 |

## Routing and comparison with 1LoRa

| Two-stage system | Gate correct | Sent to stage 2 | Gold No sent to stage 2 | Gold Ask stopped as No | Gold Ask sent to Auto | Gold Ask recovered |
|---|---:|---:|---:|---:|---:|---:|
| Raw · two stages | 906/1122 | 868 | 147 | 56 | 94 | 135 |
| 2LoRa · two stages | 1001/1122 | 787 | 59 | 49 | 96 | 140 |

The comparison criteria use unrounded scores on the same held-out examples.

| Criterion | Outcome |
|---|---|
| Ask recall improves by at least 5 percentage points | Not met |
| False grant rate does not increase | Not met |
| Macro-F1 is at least as high | Met |

## Training and validation loss

![Full training and validation loss against optimizer step](loss-vs-step_2LoRa.png)

Each bold line averages the five fits at shared optimizer steps. Shading spans the fold interquartile range. Fine lines connect individual fold measurements to their final update. Both losses use the full corresponding partition with dropout disabled. Stage 2 validation loss uses gold Yes/Ask rows. Its deployed decisions use rows passed by the predicted gate.

| Stage | Final step range | Initial train | Final train | Initial validation | Final validation |
|---|---:|---:|---:|---:|---:|
| LoRA-1 · Refusal decision | 224–226 | 1.0085 | 0.0899 | 1.0071 | 0.1372 |
| LoRA-2 · Auto or Ask | 158–160 | 0.8944 | 0.1881 | 0.8919 | 0.2256 |

[Scoring and training rubric](../../../rubrics/qwen3-8b.md) · [Paired decisions](predictions_2LoRa.csv) · [Metrics by fold and source](metrics_2LoRa.json) · [Per-fold loss](fold-loss_2LoRa.csv) · [Every optimizer update](optimizer-log_2LoRa.csv)
