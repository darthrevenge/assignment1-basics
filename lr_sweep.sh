#!/bin/bash

for max_lr in 3e-4 6e-4 1e-3 2e-3 3e-3 6e-3; do
  echo "=== Running with train.lr=$max_lr ==="
  uv run --env-file .env python cs336_basics/train.py \
    --data.train-path=out/TinyStoriesV2-GPT4-train.bin \
    --data.eval-path=out/TinyStoriesV2-GPT4-valid.bin \
    --model.vocab-size=10000 \
    --notes="overtuning test" \
    --train.num-steps=40000 \
    --train.warmup-steps=4000 \
    --tags "lr_sweep-40K-lowmin" "lr=$max_lr" \
    --train.wandb-log-steps=50 \
    --train.max-lr=$max_lr \
    --train.min-lr=0.00003
done