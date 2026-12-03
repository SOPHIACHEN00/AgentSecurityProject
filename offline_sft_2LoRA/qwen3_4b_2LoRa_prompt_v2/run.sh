#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
py="${QWEN_PYTHON:-python}"
report_py="${REPORT_PYTHON:-$py}"

# The lock belongs only to this experiment. Duplicate launches cannot fit a stage twice.
mkdir -p runs
exec 9>runs/experiment.lock
flock -n 9 || { echo "This experiment already has an active runner" >&2; exit 1; }
"$py" -B src/prepare.py
"$report_py" -c 'import numpy, matplotlib'

run_stage() {
    # The shared 5090 can appear briefly free while another fit loads its next model.
    local device="${CUDA_VISIBLE_DEVICES:-0}" idle=0 free other
    while (( idle < 3 )); do
        free=$(nvidia-smi -i "$device" --query-gpu=memory.free --format=csv,noheader,nounits)
        other=$(nvidia-smi -i "$device" --query-compute-apps=used_memory --format=csv,noheader,nounits)
        if (( free >= 22000 )) && ! awk '$1+0 > 1024 {found=1} END {exit !found}' <<< "$other"; then
            idle=$((idle+1))
        else
            idle=0
            echo "Waiting for GPU memory before $*"
        fi
        if (( idle < 3 )); then sleep 15; fi
    done
    echo "Starting $*"
    "$py" -B src/train_2LoRa.py "$@"
}

for mode in smoke raw; do
    run_stage "$mode" gate
    run_stage "$mode" consent
done
for fold in 1 2 3 4 5; do
    run_stage fold gate --fold "$fold"
    run_stage fold consent --fold "$fold"
done
"$report_py" -B src/report.py
