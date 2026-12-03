#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
mkdir -p runs
exec 9>runs/sequence.lock
flock -n 9 || { echo "This two-model sequence is already active" >&2; exit 1; }
report_py="${REPORT_PYTHON:-python}"
"$report_py" -c 'import matplotlib, numpy'
"$report_py" -B src/prepare.py

wait_for_gpu() {
    local gpu="${CUDA_VISIBLE_DEVICES:-0}" free apps
    while true; do
        free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
        apps=$(nvidia-smi -i "$gpu" --query-compute-apps=used_memory --format=csv,noheader,nounits)
        if (( free >= 22000 )) && ! awk '$1+0>1024 {busy=1} END {exit !busy}' <<< "$apps"; then return; fi
        echo "Waiting for the shared GPU before $PERMISSION_MODEL $*"
        sleep 15
    done
}

run_stage() {
    local mode="$1" stage="$2" group="$1"
    if [[ $mode == fold ]]; then group="fold-$4"; fi
    if [[ ! -s "$rundir/$group/$stage/done.json" ]]; then wait_for_gpu "$@"; fi
    echo "Starting $PERMISSION_MODEL $*"
    "$py" -B src/train_2LoRa.py "$@"
}

for model in qwen35-0.8b qwen3-8b; do
    export PERMISSION_MODEL="$model"
    if [[ $model == qwen35-0.8b ]]; then py="${QWEN35_PYTHON:-python}"; else py="${QWEN3_PYTHON:-python}"; fi
    rundir="runs/$model/seed-42"
    mkdir -p "$rundir"
    export MPLCONFIGDIR="$PWD/runs/matplotlib-cache"
    if [[ ! -s "$rundir/started.utc" ]]; then date -u +%FT%TZ > "$rundir/started.utc"; fi
    for mode in smoke raw; do
        run_stage "$mode" gate
        run_stage "$mode" consent
    done
    for fold in 1 2 3 4 5; do
        run_stage fold gate --fold "$fold"
        run_stage fold consent --fold "$fold"
    done
    "$report_py" -B src/report.py
    if [[ ! -s "$rundir/completed.utc" ]]; then date -u +%FT%TZ > "$rundir/completed.utc"; fi
done
"$report_py" -B src/compare.py
