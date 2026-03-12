#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

if [[ -f ".env" ]]; then
  set -a
  source ".env"
  set +a
fi

PYTHONPATH=. python scripts/eval/eval_game48.py \
  model_name=Qwen/Qwen3-4B-Instruct-2507 \
  test_parquet=dataset/game48/test.parquet \
  log_path=runs/game48/baseline-eval \
  k=16 \
  "$@"
