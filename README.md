# AgentSecurityProject

These offline experiments ask whether a tool may access a data attribute for a given task. Inputs are ordered `query`, `tool`, `data`. Each archive has its own code, data, English reports, scoring rubric and training/validation loss curves.

| Experiment | Final labels | Decisions / queries | Grouped cross-validation |
|---|---|---:|---|
| [Offline SFT · 1LoRA](offline_sft_1LoRA/README.md) | Yes, No, Ask | 1,122 / 258 | Five folds, seed 42 |
| [Offline SFT · 2LoRA](offline_sft_2LoRA/README.md) | Yes, No, Ask | 1,122 / 258 | Same five folds, seed 42 |
| [Old experiment · binary SFT and local case retrieval](old_experiment/README.md) | Yes, No | 1,444 / 169 | Five folds each for seeds 42, 43 and 44 |

## Three-label experiments

The single adapter makes one three-way decision. The two-adapter system first checks whether to refuse access. If the request passes, the second adapter returns Auto or Ask. Auto is scored as a final Yes.

| Model package | One adapter per fold | Two adapters per fold |
|---|---|---|
| Qwen3-4B-Instruct-2507 | [4B · 1LoRA](offline_sft_1LoRA/qwen3_4b_1LoRA/README.md) | [4B · 2LoRA](offline_sft_2LoRA/qwen3_4b_2LoRa_prompt_v2/README.md) |
| Qwen3.5-0.8B and Qwen3-8B | [0.8B and 8B · 1LoRA](offline_sft_1LoRA/qwen_08b_8b_1LoRA/README.md) | [0.8B and 8B · 2LoRA](offline_sft_2LoRA/qwen_08b_8b_2LoRa_prompt_v2/README.md) |

Both systems use the same labeled triples and held-out queries. Each dual-LoRA report compares raw and fine-tuned predictions for both systems on the same rows. Seeds 43 and 44 have not been run for either three-label experiment.

## Binary experiment

The [Yes/No results and loss curves](old_experiment/results/cross-validation.md), [rubric](old_experiment/rubric.md) and [local retrieval comparison](old_experiment/results/local-rules-comparison.md) cover four models, including Qwen3.5-2B. The dataset and decision policy differ from those of the three-label experiments, so their accuracy figures are not directly comparable.

## Shared resources

[Data licenses and notices](licenses/) · [Literature reviews](literature-reviews/)

Training environments and run instructions are listed in each archive. The default location for offline model snapshots is `models/` at the repository root. Weights and temporary run directories are excluded from Git.
