#!/bin/bash
# DIVER run on Modal: GRPO with correctness + symbolic diversity reward (λ=1.0).
# Equivalent to run_diver.sh but uses Modal GPUs instead of Tinker.
#
# Usage:
#   bash scripts/train/run_diver_modal.sh
#
# Data reuse: 15 epochs over 5k problems = ~4,700 optimizer steps.
# Re-running this script is safe — it resumes from the last saved checkpoint.
#
# After training, serve the checkpoint for eval:
#   Edit serve_modal.py: MODEL_NAME = "/checkpoints/instruct-diversity/merged"
#   modal serve scripts/eval/serve_modal.py
#   python scripts/eval/eval_openai.py \
#       base_url="<url>/v1" \
#       model_name="/checkpoints/instruct-diversity/merged" \
#       use_chat=True k=8

set -x

modal run --detach scripts/train/train_modal.py \
    --model-name    "Qwen/Qwen3.5-4B" \
    --run-name      "instruct-diversity-7" \
    --lambda-diversity 1.0 \
    --group-size    8 \
    --batch-size    8 \
    --grad-accum    4 \
    --learning-rate 1e-6 \
    --lora-rank     32 \
    --max-tokens    1024 \
    --epochs        15 \
    --save-every    50
