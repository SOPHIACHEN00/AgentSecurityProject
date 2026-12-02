# Three-label permission SFT · 1LoRa

In `1LoRa`, a single LoRA adapter learns the **Yes / No / Ask** decision jointly. Each model starts from its pinned raw checkpoint for each fold. Across five folds, this produces five independently trained adapters per model. The experiment uses one seed (42).

All entry points read [sft_dataset_1LoRa.jsonl](../../../data/processed/sft_dataset_1LoRa.jsonl). The seed-42 preparation checks the original [fold assignments and dataset SHA-256](../../../data/splits/query_folds_seed42_1LoRa.json). Run the commands below from the repository root. All new training outputs go under `runs/three-label_1LoRa/`. The published [results and loss figures](../../../results/three-label_1LoRa/README.md) are stored separately.

## Qwen3-4B-Instruct-2507 and Qwen3-8B

Use Linux, a BF16-capable GPU and the [Qwen3 requirements](../../../requirements.txt). Install NumPy and Matplotlib in the environment used to generate the report. For offline training, set `SFT_MODELS_DIR=models` and store each pinned checkpoint in `models/<checkpoint-name>/`, with its revision hash in a file called `REVISION`. Otherwise, the Qwen3 loader requests the pinned Hugging Face revisions listed in [common.py](../common.py).

```bash
set -e
p=src/sft/three_label_1LoRa
python "$p/prepare_1LoRa.py" --prepare-only --seed 42
for model in 4b 8b; do
    python "$p/run_1LoRa.py" smoke --model "$model" --seed 42
    python "$p/run_1LoRa.py" raw --model "$model" --seed 42
    for fold in 1 2 3 4 5; do
        python "$p/run_1LoRa.py" fold --fold "$fold" --model "$model" --seed 42
    done
    python "$p/report_1LoRa.py" --model "$model" --seed 42
done
```

## Qwen3.5-0.8B

Use a separate environment with PyTorch 2.11.0+cu128, Transformers 5.4.0, PEFT 0.19.1 and Accelerate 1.12.0. The shared evaluation module imports scikit-learn. Reporting also uses NumPy and Matplotlib. Place the Qwen3.5-0.8B snapshot under `models/Qwen3.5-0.8B/` and record its pinned revision, `2fc06364715b967f1860aea9cf38778875588b17`, in `REVISION`. [Qwen3.5 loader](../qwen35_cv.py)

```bash
set -e
p=src/sft/three_label_1LoRa
python "$p/prepare_1LoRa.py" --prepare-only --seed 42
python "$p/run_qwen35_1LoRa.py" --prepare-only --seed 42
python "$p/run_qwen35_1LoRa.py" --seed 42
python "$p/report_1LoRa.py" --model 0.8b --seed 42
```

## Training and evaluation

Only the system instruction and the ordered user fields `query`, `tool`, `data` enter the prompt. The assistant label and end-of-turn token contribute to loss. Metadata `query_id` and `source` support splitting and reporting. All three models used BF16, LoRA rank 8, alpha 16, dropout 0.05 on Q/K/V/O attention projections, two epochs, an effective batch of 8, AdamW with zero weight decay, and a peak learning rate of 5e-5 with 5% warmup and linear decay. Microbatch × accumulation was 4 × 2 for 0.8B and 4B, and 2 × 4 for 8B. Qwen3.5 uses text inputs and adapts its full-attention language layers.

Each smoke test makes five parameter updates and checks supervision for all 1,122 examples. The raw baseline decodes each example once. Each fold trains on four partitions and decodes its held-out queries at the final update. Generation is greedy, with up to eight new tokens and thinking disabled where supported. Training logs loss, gradient norm and learning rate at each update. Measured training and validation loss use the full partitions with dropout disabled at step 0, every 32 updates and the final step. [Label and scoring rubric](../../../results/three-label_1LoRa/rubric_1LoRa.md)
