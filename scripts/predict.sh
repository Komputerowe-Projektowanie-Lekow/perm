#!/usr/bin/env bash
# Thin wrapper: scripts/predict.sh INPUT.csv OUTPUT.csv [threads]   (CPU only; extra flags can be appended to the python call)
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=""
python predict.py --input "${1:?usage: predict.sh INPUT.csv OUTPUT.csv [threads]}" --output "${2:?output csv}" --num-threads "${3:-8}"
