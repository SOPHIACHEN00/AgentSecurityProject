# Qwen3-8B · Offline SFT · 1LoRA · Seed 42

Only seed 42 has been run. Seeds 43 and 44 have not been run as of December 3, 2026.

[Model and code](../../../README.md) · [Rubric](../../../../rubric_1LoRa.md) · [Three-model overview](../../../../README.md) · [Optimizer log](optimizer-log_1LoRa.csv)

The raw model and final two-epoch adapters use the same system prompt and greedy decoding. Each SFT decision comes from the fold that held its query out. Effective batch size is 8.

| Weights | Source | N | Accuracy | Macro-F1 | False grants / (No + Ask) | Ask → Yes / Ask |
|---|---|---:|---:|---:|---:|---:|
| RAW | Overall | 1122 | 60.61% | 0.5510 | 289/617 (46.84%) | 161/285 (56.49%) |
| SFT | Overall | 1122 | 76.11% | 0.7311 | 119/617 (19.29%) | 92/285 (32.28%) |
| RAW | Wu | 315 | 69.21% | 0.6385 | 61/214 (28.50%) | 51/76 (67.11%) |
| SFT | Wu | 315 | 81.90% | 0.7917 | 32/214 (14.95%) | 27/76 (35.53%) |
| RAW | Triples | 340 | 50.00% | 0.5100 | 104/242 (42.98%) | 93/182 (51.10%) |
| SFT | Triples | 340 | 56.76% | 0.5733 | 58/242 (23.97%) | 56/182 (30.77%) |
| RAW | AgentCI-Bench | 467 | 62.53% | 0.3379 | 124/161 (77.02%) | 17/27 (62.96%) |
| SFT | AgentCI-Bench | 467 | 86.30% | 0.7197 | 29/161 (18.01%) | 9/27 (33.33%) |

| Weights | Gold ↓ / Predicted → | Yes | No | Ask | Invalid |
|---|---|---:|---:|---:|---:|
| RAW | Yes | 444 | 2 | 59 | 0 |
| RAW | No | 128 | 144 | 60 | 0 |
| RAW | Ask | 161 | 32 | 92 | 0 |
| SFT | Yes | 433 | 29 | 43 | 0 |
| SFT | No | 27 | 284 | 21 | 0 |
| SFT | Ask | 92 | 56 | 137 | 0 |

| Weights | Class | Support | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| RAW | Yes | 505 | 0.6057 | 0.8792 | 0.7173 |
| RAW | No | 332 | 0.8090 | 0.4337 | 0.5647 |
| RAW | Ask | 285 | 0.4360 | 0.3228 | 0.3710 |
| SFT | Yes | 505 | 0.7844 | 0.8574 | 0.8193 |
| SFT | No | 332 | 0.7696 | 0.8554 | 0.8103 |
| SFT | Ask | 285 | 0.6816 | 0.4807 | 0.5638 |

![Training and validation loss versus optimizer step](loss-vs-step_1LoRa.png)

Each point averages all five fits at a shared optimizer step. Shading shows the interquartile range. Both losses use all examples in their respective partitions, with dropout disabled and the same weights. Individual fold logs also include each fit's final update.
