# Qwen3-4B-Instruct-2507 · Offline SFT · 1LoRA

**Only seed 42 has been run. Seeds 43 and 44 have not been run as of December 3, 2026.** Each of the five folds trained a fresh adapter to predict Yes, No or Ask.

[English report](results/seed-42/results_1LoRa.md) · [Training and validation loss](results/seed-42/loss-vs-step_1LoRa.png) · [Rubric](../rubric_1LoRa.md) · [Three-model overview](../README.md)

## Results

| Weights | Accuracy | Macro-F1 | False grants / 617 | Ask → Yes / 285 | Ask recall |
|---|---:|---:|---:|---:|---:|
| Raw | 56.42% | 0.5396 | 212 (34.36%) | 123 (43.16%) | 52.28% |
| Single LoRA | 72.55% | 0.7027 | 147 (23.82%) | 80 (28.07%) | 55.44% |

[Paired predictions](results/seed-42/predictions_1LoRa.csv) · [Per-fold metrics](results/seed-42/metrics_1LoRa.json) · [Per-step log](results/seed-42/optimizer-log_1LoRa.csv) · [Per-fold loss](results/seed-42/fold-loss_1LoRa.csv) · [Training environment](results/seed-42/environment_1LoRa.json)

## Run on the RTX 5090

Use the [environment and checkpoint instructions](../src/README.md). From this folder, run `bash run.sh --prepare-only` to validate the data or `bash run.sh` to run the 4B experiment. The default checkpoint is `../../models/Qwen3-4B-Instruct-2507/`.

The [4B runner](run.sh) uses the [Qwen3 trainer](../src/run_1LoRa.py) with a microbatch of 4 and two accumulation steps. It adapts the Q/K/V/O attention projections for two epochs. New outputs go to `runs/seed-42/` in this folder.

[Prompt](../prompts/permission_1LoRa.txt) · [Dataset](../data/sft_dataset_1LoRa.jsonl) · [Frozen folds](../data/query_folds_seed42_1LoRa.json) · [Model loading and decoding](../src/model_io_1LoRa.py) · [Loss callback](../src/monitor_1LoRa.py) · [Scoring and plotting](../src/report_1LoRa.py)
