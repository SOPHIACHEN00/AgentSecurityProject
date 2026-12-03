# Running offline SFT with one LoRA adapter

[Three-model results](../README.md) · [Qwen3-4B runner](../qwen3_4b_1LoRA/run.sh) · [Qwen3.5-0.8B and Qwen3-8B runner](../qwen_08b_8b_1LoRA/run.sh)

## Prepare the folds

Run these commands from `offline_sft_1LoRA/`. Preparation needs only Python 3.10 or later. It checks the dataset hash, recreates the seed-42 query groups and compares them with the frozen plan. The commands exit before loading model weights.

```bash
bash qwen3_4b_1LoRA/run.sh --prepare-only
bash qwen_08b_8b_1LoRA/run.sh --prepare-only
```

## Training environments

Use Linux and a BF16-capable CUDA GPU. Install the [Qwen3 requirements](../requirements-qwen3.txt) for 4B and 8B and the [Qwen3.5 requirements](../requirements-qwen35.txt) for 0.8B in separate environments. The [reporting dependencies](../requirements-report.txt) are needed by the interpreter that generates the tables and figures.

The runners use local snapshots in `models/<checkpoint-name>/` at the repository root. Each snapshot needs a tokenizer, weights and a `REVISION` file containing the hash pinned in [model_io_1LoRa.py](model_io_1LoRa.py). Set `SFT_MODELS_DIR` to use a different snapshot directory. Relative paths for this variable resolve from the repository root. The default shell runners use local files only.

Set `QWEN3_PYTHON`, `QWEN35_PYTHON` and `REPORT_PYTHON` to your interpreters. Relative interpreter paths resolve from `offline_sft_1LoRA/`. Each trainer defaults to the active `python`. Reporting defaults to the corresponding training interpreter.

```bash
bash qwen3_4b_1LoRA/run.sh
bash qwen_08b_8b_1LoRA/run.sh
```

Each model runs a five-update smoke test, a frozen baseline and five independent fits. The combined runner finishes 0.8B and its report before loading 8B. A separate adapter is trained for each held-out fold. The runners write a shared plan in `runs/seed-42/` and new measurements under each model package's `runs/`. They leave the archived `results/` unchanged.

## Code and training settings

| Implementation | Files |
|---|---|
| Source validation and fold assignment | [prepare_1LoRa.py](prepare_1LoRa.py) |
| Model revisions, answer mask and greedy decoding | [model_io_1LoRa.py](model_io_1LoRa.py) |
| Qwen3 training and full-partition loss | [run_1LoRa.py](run_1LoRa.py) · [monitor_1LoRa.py](monitor_1LoRa.py) |
| Qwen3.5 training and full-partition loss | [run_qwen35_1LoRa.py](run_qwen35_1LoRa.py) |
| Per-fold checks, metrics and plots | [report_1LoRa.py](report_1LoRa.py) |

The trainers read the exact system message and ordered user fields from the [dataset](../data/sft_dataset_1LoRa.jsonl). The [standalone prompt](../prompts/permission_1LoRa.txt) is a copy for review. The query ID and source stay outside the model input. Only the assistant label and end-of-turn token are supervised.

All fits use BF16, two epochs, LoRA rank 8, alpha 16, dropout 0.05 and an effective batch of 8. AdamW uses zero weight decay, a peak learning rate of 5e-5, 5% warmup and linear decay. Evaluation uses the final update, greedy decoding with up to eight new tokens and thinking disabled where supported.

Training logs loss, gradient norm and learning rate at each update. The loss plots use separate measurements on both full partitions with dropout disabled at step 0, every 32 updates and the last update. [Label and scoring rubric](../rubric_1LoRa.md)
