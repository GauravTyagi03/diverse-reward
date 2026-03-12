#!/bin/bash
# Baseline run on Modal: standard GRPO with correctness reward only (λ=0).
# Equivalent to run_baseline.sh but uses Modal GPUs instead of Tinker.
#
# Usage:
#   bash scripts/train/run_baseline_modal.sh

set -x

modal run --detach scripts/train/train_modal.py \
    --model-name    "Qwen/Qwen3.5-4B-Base" \
    --run-name      "base-model-baseline" \
    --lambda-diversity 0.0 \
    --group-size    8 \
    --batch-size    8 \
    --grad-accum    4 \
    --learning-rate 1e-6 \
    --lora-rank     32 \
    --max-tokens    1024 \
    --epochs        3 \
    --save-every    100
