# Old experiment · Binary Yes/No permission SFT

This archive covers the original task-necessity policy. Each model used one adapter per fold and answered Yes or No. The four models shared five query-grouped folds for each of seeds 42, 43 and 44. The local case retrieval experiment used the same partitions.

[Raw vs. SFT results](results/cross-validation.md) · [Scoring rubric](rubric.md) · [Per-seed scores](results/cross-validation-reference.csv) · [Local retrieval comparison](results/local-rules-comparison.md)

| Model | Training and validation loss | Training code |
|---|---|---|
| Qwen3.5-0.8B | [Loss vs. step](results/cv-qwen35-0.8b-loss.png) | [Qwen3.5](src/sft/qwen35_cv.py) |
| Qwen3.5-2B | [Loss vs. step](results/cv-qwen35-2b-loss.png) | [Qwen3.5](src/sft/qwen35_cv.py) |
| Qwen3-4B-Instruct-2507 | [Loss vs. step](results/cv-qwen3-4b-loss.png) | [Qwen3](src/sft/train.py) |
| Qwen3-8B | [Loss vs. step](results/cv-qwen3-8b-loss.png) | [Qwen3](src/sft/train.py) |

[Dataset](data/processed/wu_ci_work_sft_reviewed.jsonl) · [Frozen folds](data/splits/permission-cv-plan.json) · [Repository overview](../README.md)

## Binary permission dataset

`data/processed/wu_ci_work_sft_reviewed.jsonl` contains 1,444 reviewed decisions from 169 queries, with 871 Yes and 573 No labels. Each line contains a chat prompt, an assistant completion and a metadata field called `query_id`. The model receives the prompt. The split algorithm uses the ID to keep all decisions for a query together.

The reviewed data adapts the tool-specific permission lists in [Wu et al.'s dataset](https://github.com/llm-platform-security/ai-agent-permissions/tree/ec777f9d81d662c0df8b75c1aba9e381680f1e77) and the task and data attributes in [Microsoft CI-Work](https://github.com/microsoft/CI-Work/tree/50e6b18a606467e4ec3cac4a57e0c6cca8eb2752). The release converts these sources to reviewed binary permission decisions and formats them for chat SFT. The respective upstream notices are in [licenses/Wu.txt](../licenses/Wu.txt) and [licenses/CI-Work.txt](../licenses/CI-Work.txt).

## Setup

Use Linux with a BF16-capable CUDA GPU. The pinned environment targets a single RTX 5090 with CUDA 12.8 PyTorch wheels and Python 3.13. Run the commands below from `old_experiment/`. Use a fresh checkout for reruns because the Qwen3.5 plotting and local retrieval scripts write into `results/`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The first model load downloads a pinned revision from Hugging Face. For offline use, set `SFT_MODELS_DIR=models` to read snapshots from the repository root (one level above this folder). The checkpoint folders are named `Qwen3-4B-Instruct-2507` and `Qwen3-8B`. Each snapshot needs its model and tokenizer files and a text file named `REVISION` with the commit pinned in `src/sft/common.py`.

## Train and evaluate one fold

The commands use seed 42 and fold 1 by default. Four folds supply training data and the fifth supplies held-out evaluation data. Output directories must be new. To run Qwen3-8B, use `--model 8b` throughout and choose new output directories.

```bash
python src/sft/evaluate.py --model 4b --output-dir runs/4b-base
python src/sft/train.py --model 4b --output-dir runs/4b-train
python src/sft/evaluate.py --model 4b --adapter runs/4b-train/adapter --output-dir runs/4b-sft
```

Training uses two epochs, BF16, an effective batch size of eight, and LoRA on the attention projections. Qwen3-4B-Instruct-2507 uses four examples per device step with two accumulation steps. Qwen3-8B uses two examples with four accumulation steps. The learning rate peaks at 0.00005 after a 5% warmup and decays linearly. Only the answer and end-of-turn token contribute to the loss. Training logs loss at each optimizer update and saves the final adapter. Evaluation uses greedy decoding, with thinking disabled for Qwen3-8B.

## Repeated five-fold cross-validation

```bash
# Inspect fold assignments without loading weights.
python src/sft/cross_validate.py --prepare-only --output-dir runs/fold-plan

# Smoke test both sizes on the first fold of seed 42, five updates each.
python src/sft/cross_validate.py --smoke --output-dir runs/smoke

# Run all 30 fits and paired base/adapter evaluations.
python src/sft/cross_validate.py --output-dir runs/cv
```

Each of the seeds 42, 43 and 44 defines five folds grouped by query ID and balanced by data source and group size. Both model sizes use the same folds. Each run starts from pinned base weights. The held-out fold is used after the fixed training schedule. For each repeat, every example contributes one held-out prediction per model and condition.

Each evaluation writes `predictions.jsonl` and `metrics.json`. The cross-validation runner pools predictions within each repeat and writes the mean and sample standard deviation across repeats to `summary.json`. Reported metrics include accuracy, Macro-F1, FP (gold No, predicted Yes), FN (gold Yes, predicted No), FPR and FNR. Other outputs count as incorrect and are also reported separately. A smoke summary covers only its single held-out fold.

### Qwen3.5-0.8B and Qwen3.5-2B

These checkpoints use a newer Transformers runtime. The RTX 5090 experiment used PyTorch 2.11.0+cu128, Transformers 5.4.0, PEFT 0.19.1, Accelerate 1.12.0, huggingface-hub 1.33.0, flash-linear-attention and fla-core 0.4.2. Download the revisions listed in `src/sft/qwen35_cv.py` to `../models/Qwen3.5-0.8B` and `../models/Qwen3.5-2B`, and write the matching commit hash in each snapshot's `REVISION` file.

```bash
python src/sft/qwen35_cv.py --run runs/qwen35-3x5 --reference-plan data/splits/permission-cv-plan.json
python src/sft/report_qwen35_cv.py --run runs/qwen35-3x5
```

The runner uses the same query partitions and evaluates each original checkpoint once on all rows. Each fold starts from the original weights, updates the language model's full-attention Q/K/V/O adapters for two epochs with batches of eight, and decodes held-out decisions greedily with thinking disabled. It saves each update's loss, learning rate and gradient norm in `steps.jsonl`. Reporting uses NumPy and Matplotlib, checks the predictions against the original examples, and writes per-repeat scores, a summary, and English training/validation figures.

## Local case retrieval for permission decisions

How much does a larger case library help when a model always sees 32 examples? On the same 15 held-out folds, we gave each frozen checkpoint its 32 closest labeled examples from a library containing 25%, 50% or 100% of the training queries. Each fold uses nested libraries sampled by data source. TF-IDF ranks the original query, tool and data text, and all four models use the same ranked examples. [Fold assignments](data/splits/permission-cv-plan.json) · [Experiment code](src/local_rules)

Expanding the library from 25% to 100% changed mean accuracy by +0.72 percentage points for Qwen3-4B-Instruct-2507, −0.48 for Qwen3-8B, +1.96 for Qwen3.5-2B and +0.88 for Qwen3.5-0.8B. All four scored higher with the full library than with Raw, and SFT had the highest mean accuracy for each checkpoint. For Qwen3.5-0.8B, moving from Raw to the full library increased false permits from 4 to 83.33 per 1,444 decisions and reduced false denials from 786 to 381.67. [Four comparison tables and conclusions](results/local-rules-comparison.md)

The CSV files retain the unrounded scores. Raw is one measured evaluation on 1,444 decisions. For SFT and Local Rules, each seed covers the full dataset once across five held-out folds. The summary reports the mean and sample standard deviation over seeds 42, 43 and 44. [Summary CSV](results/local-rules-summary.csv) · [Local Rules per seed](results/local-rules-per-seed.csv) · [Raw and SFT reference scores](results/cross-validation-reference.csv)

To reproduce the RTX 5090 run, use the two Python environments described above. Put each of the four pinned snapshots in `../models/<checkpoint-name>/`, with its commit hash in `REVISION`. The runner prepares the shared retrievals, runs the four frozen checkpoints, audits the 51,984 predictions and writes the comparison tables. [Pinned revisions](src/local_rules/prepare.py)

```bash
QWEN3_PYTHON=.venv/bin/python QWEN35_PYTHON=.venv-q35/bin/python \
  bash src/local_rules/run.sh runs/local-rules-32shot-cv
```

The selected query IDs, ranked example line numbers, similarity scores, per-case predictions and metric CSVs are written under the specified run directory. The report uses the published Raw and SFT reference scores. If you have the original prediction archives, pass both `--qwen3-history` and `--qwen35-history` to `src/local_rules/report.py` to rescore those predictions as well.
