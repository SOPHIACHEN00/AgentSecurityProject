# Qwen3.5-0.8B and Qwen3-8B · Offline SFT · 1LoRA

**Only seed 42 has been run. Seeds 43 and 44 have not been run as of December 3, 2026.** Both models used the same five query-grouped folds as 4B. Each model and fold has one adapter for Yes, No and Ask.

| Model | English report | Training and validation | Training code | Optimizer log |
|---|---|---|---|---|
| Qwen3.5-0.8B | [Results](results/qwen35-0.8b/seed-42/results_1LoRa.md) | [Loss vs. step](results/qwen35-0.8b/seed-42/loss-vs-step_1LoRa.png) | [Trainer](../src/run_qwen35_1LoRa.py) | [CSV](results/qwen35-0.8b/seed-42/optimizer-log_1LoRa.csv) |
| Qwen3-8B | [Results](results/qwen3-8b/seed-42/results_1LoRa.md) | [Loss vs. step](results/qwen3-8b/seed-42/loss-vs-step_1LoRa.png) | [Trainer](../src/run_1LoRa.py) | [CSV](results/qwen3-8b/seed-42/optimizer-log_1LoRa.csv) |

[Three-model comparison](../README.md) · [Label and metric rubric](../rubric_1LoRa.md) · [Prompt](../prompts/permission_1LoRa.txt) · [Dataset](../data/sft_dataset_1LoRa.jsonl) · [Frozen folds](../data/query_folds_seed42_1LoRa.json)

## Run on the RTX 5090

The [runner](run.sh) finishes Qwen3.5-0.8B and its report before starting Qwen3-8B. Follow the [environment and checkpoint instructions](../src/README.md) to select the two interpreters. From this folder, use `bash run.sh --prepare-only` for data checks or `bash run.sh` for training and evaluation. New outputs go to `runs/<model>/seed-42/` in this folder.

Qwen3.5-0.8B uses text inputs and adapts Q/K/V/O in the language model's full-attention layers. Its microbatch of 4 accumulates over 2 steps. Qwen3-8B adapts Q/K/V/O using a microbatch of 2 over 4 steps. Both models train for two epochs with effective batch size 8.
