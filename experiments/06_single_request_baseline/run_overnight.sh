#!/usr/bin/env bash
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

echo "START: $(date)"

nvidia-smi
ollama --version
ollama list

echo "===== SMOKE TEST ====="
"/home/arbi/ollama2jev/.venv-e1b/bin/python" -u "experiments/06_single_request_baseline/scripts/run_overnight.py" --smoke

echo "===== FULL BENCHMARK ====="
"/home/arbi/ollama2jev/.venv-e1b/bin/python" -u "experiments/06_single_request_baseline/scripts/run_overnight.py"

echo "FINISHED: $(date)"
