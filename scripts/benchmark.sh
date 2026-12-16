#!/usr/bin/env bash
# CPU throughput / peak RAM: scripts/benchmark.sh INPUT.csv [threads...]   -> benchmarks/throughput_local.json
set -euo pipefail
cd "$(dirname "$0")/.."
in="${1:?usage: benchmark.sh INPUT.csv [threads...]}"; shift
python benchmarks/throughput.py --input "$in" --threads ${@:-1 8} --repeats 3 --output benchmarks/throughput_local.json
