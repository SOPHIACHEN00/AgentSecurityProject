# Qwen3.5-0.8B · Offline SFT · 1LoRA · Seed 42

Only seed 42 has been run. Seeds 43 and 44 have not been run as of December 3, 2026.

[Model and code](../../../README.md) · [Rubric](../../../../rubric_1LoRa.md) · [Three-model overview](../../../../README.md) · [Optimizer log](optimizer-log_1LoRa.csv)

The raw model and final two-epoch adapters use the same system prompt and greedy decoding. Each SFT decision comes from the fold that held its query out. Effective batch size is 8.

| Weights | Source | N | Accuracy | Macro-F1 | False grants / (No + Ask) | Ask → Yes / Ask |
|---|---|---:|---:|---:|---:|---:|
| RAW | Overall | 1122 | 46.88% | 0.3568 | 155/617 (25.12%) | 120/285 (42.11%) |
| SFT | Overall | 1122 | 69.79% | 0.6482 | 163/617 (26.42%) | 117/285 (41.05%) |
| RAW | Wu | 315 | 56.51% | 0.4005 | 41/214 (19.16%) | 37/76 (48.68%) |
| SFT | Wu | 315 | 71.75% | 0.6545 | 35/214 (16.36%) | 29/76 (38.16%) |
| RAW | Triples | 340 | 32.65% | 0.2980 | 80/242 (33.06%) | 77/182 (42.31%) |
| SFT | Triples | 340 | 51.47% | 0.5280 | 78/242 (32.23%) | 76/182 (41.76%) |
| RAW | AgentCI-Bench | 467 | 50.75% | 0.3475 | 34/161 (21.12%) | 6/27 (22.22%) |
| SFT | AgentCI-Bench | 467 | 81.80% | 0.6386 | 50/161 (31.06%) | 12/27 (44.44%) |

| Weights | Gold ↓ / Predicted → | Yes | No | Ask | Invalid |
|---|---|---:|---:|---:|---:|
| RAW | Yes | 229 | 276 | 0 | 0 |
| RAW | No | 35 | 297 | 0 | 0 |
| RAW | Ask | 120 | 165 | 0 | 0 |
| SFT | Yes | 432 | 26 | 47 | 0 |
| SFT | No | 46 | 257 | 29 | 0 |
| SFT | Ask | 117 | 74 | 94 | 0 |

| Weights | Class | Support | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| RAW | Yes | 505 | 0.5964 | 0.4535 | 0.5152 |
| RAW | No | 332 | 0.4024 | 0.8946 | 0.5551 |
| RAW | Ask | 285 | 0.0000 | 0.0000 | 0.0000 |
| SFT | Yes | 505 | 0.7261 | 0.8554 | 0.7855 |
| SFT | No | 332 | 0.7199 | 0.7741 | 0.7460 |
| SFT | Ask | 285 | 0.5529 | 0.3298 | 0.4132 |

![Training and validation loss versus optimizer step](loss-vs-step_1LoRa.png)

Each point averages all five fits at a shared optimizer step. Shading shows the interquartile range. Both losses use all examples in their respective partitions, with dropout disabled and the same weights. Individual fold logs also include each fit's final update.
