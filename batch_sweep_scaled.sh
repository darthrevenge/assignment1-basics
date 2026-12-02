#!/bin/bash

for batch in 8 16 32 64 96 128 192 256 384; do
  max_lr=$(awk -v b="$batch" 'BEGIN { printf "%.6g", 0.002 * sqrt(b / 32) }')
  echo "=== Running with batch=$batch, max_lr=$max_lr ==="
  uv run --env-file .env python cs336_basics/train.py \
    --data.train-path=out/TinyStoriesV2-GPT4-train.bin \
    --data.eval-path=out/TinyStoriesV2-GPT4-valid.bin \
    --model.vocab-size=10000 \
    --notes="batch test" \
    --tags "batch_sz_lr" "batch=$batch" "lr=$max_lr" \
    --train.wandb-log-steps=50 \
    --train.checkpoint-steps=0.2 \
    --train.batch-size=$batch \
    --train.max-lr=$max_lr \
    --train.min-lr=0.00003
done