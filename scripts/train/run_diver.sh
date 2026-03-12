#!/bin/bash
# DIVER run: GRPO with correctness + symbolic diversity reward (λ=0.1).

set -x

python scripts/train/train_game48.py \
    model_name=Qwen/Qwen3-8B \
    log_path=runs/game48/diver-instruct \
    train_parquet=dataset/game48/train.parquet \
    lambda_diversity=0.1 \
    batch_size=64 \
    group_size=8 \
    lora_rank=32 \
    learning_rate=1e-6 \
    max_tokens=256 \
    save_every=50
