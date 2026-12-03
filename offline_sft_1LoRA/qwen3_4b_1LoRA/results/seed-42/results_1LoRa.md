# Qwen3-4B-Instruct-2507 · Offline SFT · 1LoRA · Seed 42

Only seed 42 has been run. Seeds 43 and 44 have not been run as of December 3, 2026.

[Model and code](../../README.md) · [Rubric](../../../rubric_1LoRa.md) · [Three-model overview](../../../README.md) · [Optimizer log](optimizer-log_1LoRa.csv)

The raw model and final two-epoch adapters use the same system prompt and greedy decoding. Each SFT decision comes from the fold that held its query out. Effective batch size is 8.

| Weights | Source | N | Accuracy | Macro-F1 | False grants / (No + Ask) | Ask → Yes / Ask |
|---|---|---:|---:|---:|---:|---:|
| RAW | Overall | 1122 | 56.42% | 0.5396 | 212/617 (34.36%) | 123/285 (43.16%) |
| SFT | Overall | 1122 | 72.55% | 0.7027 | 147/617 (23.82%) | 80/285 (28.07%) |
| RAW | Wu | 315 | 61.59% | 0.6069 | 46/214 (21.50%) | 34/76 (44.74%) |
| SFT | Wu | 315 | 79.37% | 0.7803 | 20/214 (9.35%) | 14/76 (18.42%) |
| RAW | Triples | 340 | 51.18% | 0.5113 | 80/242 (33.06%) | 76/182 (41.76%) |
| SFT | Triples | 340 | 57.06% | 0.5735 | 57/242 (23.55%) | 54/182 (29.67%) |
| RAW | AgentCI-Bench | 467 | 56.75% | 0.3565 | 86/161 (53.42%) | 13/27 (48.15%) |
| SFT | AgentCI-Bench | 467 | 79.23% | 0.6276 | 70/161 (43.48%) | 12/27 (44.44%) |

| Weights | Gold ↓ / Predicted → | Yes | No | Ask | Invalid |
|---|---|---:|---:|---:|---:|
| RAW | Yes | 361 | 7 | 137 | 0 |
| RAW | No | 89 | 123 | 120 | 0 |
| RAW | Ask | 123 | 13 | 149 | 0 |
| SFT | Yes | 428 | 26 | 51 | 0 |
| SFT | No | 67 | 228 | 37 | 0 |
| SFT | Ask | 80 | 47 | 158 | 0 |

| Weights | Class | Support | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| RAW | Yes | 505 | 0.6300 | 0.7149 | 0.6698 |
| RAW | No | 332 | 0.8601 | 0.3705 | 0.5179 |
| RAW | Ask | 285 | 0.3670 | 0.5228 | 0.4313 |
| SFT | Yes | 505 | 0.7443 | 0.8475 | 0.7926 |
| SFT | No | 332 | 0.7575 | 0.6867 | 0.7204 |
| SFT | Ask | 285 | 0.6423 | 0.5544 | 0.5951 |

![Training and validation loss versus optimizer step](loss-vs-step_1LoRa.png)

Each point averages all five fits at a shared optimizer step. Shading shows the interquartile range. Both losses use all examples in their respective partitions, with dropout disabled and the same weights. Individual fold logs also include each fit's final update.
