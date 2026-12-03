# Qwen3.5-0.8B and Qwen3-8B two-stage LoRA experiments

**As of December 3, 2026, only seed 42 has been run. Seeds 43 and 44 have not been run.**

## Experiment archive

[Three-model overview](../README.md)

Each model completed one five-fold cross-validation run grouped by query ID. The [English comparison table](results/comparison.md) pools the held-out predictions from those five folds for each model and records the server execution times.

| Model | English report | Loss vs. optimizer step | Training code |
|---|---|---|---|
| Qwen3.5-0.8B | [Seed 42 results](results/qwen35-0.8b/seed-42/results_2LoRa.md) | [Training and validation](results/qwen35-0.8b/seed-42/loss-vs-step_2LoRa.png) | [Qwen3.5 trainer](src/train_qwen35.py) |
| Qwen3-8B | [Seed 42 results](results/qwen3-8b/seed-42/results_2LoRa.md) | [Training and validation](results/qwen3-8b/seed-42/loss-vs-step_2LoRa.png) | [Qwen3 trainer](src/train_2LoRa.py) |

Both models share the [server runner](run.sh), [stage routing](src/train_2LoRa.py), [model loading and decoding](src/model_io.py), [per-model reporting](src/report.py) and [comparison script](src/compare.py).

The runner finishes the 0.8B model, including its five folds and report, before starting any 8B model process. Each model is evaluated against its own frozen direct and single-LoRA predictions on the same 1,122 decisions. The two system prompts and the seed-42 query grouping are identical to the Qwen3-4B two-stage experiment.

## Run

Use the server's existing checkpoints in `../../models/` relative to this folder. Select the Qwen3.5, Qwen3 and plotting interpreters through `QWEN35_PYTHON`, `QWEN3_PYTHON` and `REPORT_PYTHON`, respectively. The two training environments have separate requirements files. Both models use the plotting environment in `requirements-report.txt`.

```bash
bash run.sh
```

Each model runs five smoke updates per stage, evaluates the frozen two-stage baseline once and trains ten independent adapters across five held-out query groups. Only the answer and end-of-turn tokens contribute to loss. Each update records training loss, learning rate and gradient norm. Both stage losses are measured with dropout disabled on their entire training and validation partitions at step zero, every 32 updates and the last step.

| Model | Effective batch | Training implementation | Rubric |
|---|---:|---|---|
| Qwen3.5-0.8B | 4 × 2 = 8 | Text-only PyTorch training with Transformers 5.4 and Q/K/V/O in the language model's full self-attention layers | [Training and scoring](rubrics/qwen35-0.8b.md) |
| Qwen3-8B | 2 × 4 = 8 | TRL SFTTrainer with Transformers 4.57 and Q/K/V/O attention projections | [Training and scoring](rubrics/qwen3-8b.md) |

The runner creates `runs/<model>/seed-42/` on the server for adapter weights, per-stage predictions, training logs and run metadata. These directories are excluded from Git. The published `results/<model>/seed-42/` folders contain English reports, loss figures, optimizer logs, paired predictions and machine-readable metrics. Each final decision uses the first stage's actual prediction to route to the second. An invalid output is scored as an error.

[Settings](settings.json) · [Refusal prompt](prompts/lora1_gate.txt) · [Auto/Ask prompt](prompts/lora2_consent.txt) · [Source decisions](data/sft_dataset.jsonl) · [Frozen fold assignment](data/query_folds_seed42.json)
