#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# > 1 )) || [[ $# == 1 && "$1" != "--prepare-only" ]]; then
    echo "Usage: bash run.sh [--prepare-only]" >&2
    exit 2
fi
q3=${QWEN3_PYTHON:-python}
q35=${QWEN35_PYTHON:-python}
export SFT_MODELS_DIR="${SFT_MODELS_DIR:-models}"
export HF_HUB_OFFLINE=1
"$q3" -B src/prepare_1LoRa.py --prepare-only --seed 42
"$q35" -B src/run_qwen35_1LoRa.py --prepare-only --seed 42
if [[ ${1:-} == --prepare-only ]]; then exit 0; fi

"$q35" -B src/run_qwen35_1LoRa.py --seed 42
"${REPORT_PYTHON:-$q35}" -B src/report_1LoRa.py --model 0.8b --seed 42

"$q3" -B src/run_1LoRa.py smoke --model 8b --seed 42
"$q3" -B src/run_1LoRa.py raw --model 8b --seed 42
for fold in 1 2 3 4 5; do
    "$q3" -B src/run_1LoRa.py fold --model 8b --fold "$fold" --seed 42
done
"${REPORT_PYTHON:-$q3}" -B src/report_1LoRa.py --model 8b --seed 42
