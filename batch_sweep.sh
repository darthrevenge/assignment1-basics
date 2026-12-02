#!/bin/bash

for batch in 1 2 4 8 16 32 64 128 256 512; do
  echo "=== Running with train.lr=$max_lr ==="
  uv run --env-file .env python cs336_basics/train.py \
    --data.train-path=out/TinyStoriesV2-GPT4-train.bin \
    --data.eval-path=out/TinyStoriesV2-GPT4-valid.bin \
    --model.vocab-size=10000 \
    --notes="batch test" \
    --tags "batch_size" "batch=$batch" \
    --train.wandb-log-steps=50 \
    --train.checkpoint-steps=0.2 \
    --train.batch-size=$batch \
    --train.max-lr=0.002 \
    --train.min-lr=0.00003
done