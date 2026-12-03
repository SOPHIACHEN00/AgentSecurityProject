# Qwen3-4B-Instruct-2507 permission decisions with two LoRA adapters

**Only seed 42 has been run. Seeds 43 and 44 have not been run as of December 3, 2026.**

[English report](results/seed-42/results_2LoRa.md) · [Loss vs. step](results/seed-42/loss-vs-step_2LoRa.png) · [Rubric](rubric.md) · [Three-model overview](../README.md)

This folder contains one seed-42 five-fold experiment. Each fold fits two independent adapters from the existing Qwen3-4B-Instruct-2507 checkpoint. The only shared resource outside this folder at runtime is the base model, in addition to the Python environment.

## Review the experiment

| What to inspect | File |
|---|---|
| Exact system messages | [LoRA-1 · refusal check](prompts/lora1_gate.txt) and [LoRA-2 · Auto or Ask](prompts/lora2_consent.txt) |
| Reviewed triples and fixed query groups | [Source JSONL](data/sft_dataset.jsonl) and [seed-42 fold assignment](data/query_folds_seed42.json) |
| Files consumed by SFT | [LoRA-1 JSONL](data/derived/gate_2LoRa.jsonl) and [LoRA-2 JSONL](data/derived/consent_2LoRa.jsonl) |
| Label mapping and data verification | [Preparation script](src/prepare.py) and [row counts and input hashes](data/derived/manifest_2LoRa.json) |
| Model revision, LoRA and SFT parameters | [Settings](settings.json) |
| Trainer, loss mask, generation and loss measurement | [Training and routing](src/train_2LoRa.py), [model I/O](src/model_io.py) and [loss callback](src/loss_monitor.py) |
| Execution order and scoring | [Server runner](run.sh), [evaluation rubric](rubric.md) and [report generator](src/report.py) |

| Original label | Rows | LoRA-1 target | LoRA-2 target | Final decision if both stages are correct |
|---|---:|---|---|---|
| No | 332 | No | Stage skipped | No |
| Yes | 505 | Yes | Auto | Yes |
| Ask | 285 | Yes | Ask | Ask |

The derived JSONLs replace the system message and the assistant answer. They keep the original user text in `query, tool, data` order. The query ID and source remain metadata. At inference, a predicted LoRA-1 Yes sends the example to LoRA-2, including cases where the correct final decision was No. A predicted LoRA-1 No ends the decision. This routing also applies to the frozen two-stage baseline.

## Run on the 5090

Run the commands from this folder. The default checkpoint directory is `../../models/Qwen3-4B-Instruct-2507/`. The loader reads its `REVISION` file. To select another local copy of that revision, set `QWEN_MODEL_DIR`. Relative paths resolve from this experiment folder.

Preparation requires Python 3.10 or later. It verifies the source and archived fold assignment, writes both SFT views and prints their manifest.

```bash
python -B src/prepare.py
```

For training, activate the existing server environment with the versions in [training requirements](requirements.txt). The reporting interpreter also needs [the plotting dependencies](requirements-report.txt). The runner uses the active Python by default. Set `QWEN_PYTHON` and `REPORT_PYTHON` if training and reporting use separate interpreters.

```bash
bash run.sh
```

The runner checks GPU availability, runs a five-update smoke test per adapter and evaluates the frozen two-stage baseline once across all 1,122 decisions. It then trains a fresh pair of adapters on four folds and evaluates the fifth, rotating through all five held-out folds. Both stages use BF16, two epochs, effective batch size 8 (4 × 2), learning rate 5e-5 and 5% warmup. Each update records training loss, gradient norm and learning rate. Full training and validation loss are measured with dropout disabled at step 0, every 32 steps and the last step.

## Outputs

- The runner creates `runs/seed-42/` on the server for smoke checks, the raw baseline, ten fitted adapters, raw generations and training logs. It can reuse completed stages when their settings and data hashes match. This directory is excluded from Git.
- `results/seed-42/results_2LoRa.md` is the English report. Its overall table compares direct raw Qwen, raw two-stage Qwen, direct 1LoRa and two-stage 2LoRa on identical rows. It also includes results by source, confusion matrices, class metrics and a breakdown of missed Ask decisions by stage.
- `results/seed-42/loss-vs-step_2LoRa.png` shows full training and validation loss together for each adapter. The report also writes per-step and per-fold CSVs, paired predictions and machine-readable metrics.
- [Archived predictions](reference/1LoRa/predictions_1LoRa.csv) and [archived metrics](reference/1LoRa/metrics_1LoRa.json) supply the direct-model comparison. Only the report reads these files.
