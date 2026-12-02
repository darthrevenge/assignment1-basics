#!/bin/bash

for batch in 256 256 192 128 96 64 32 16 384 512; do
  max_lr=$(awk -v b="$batch" 'BEGIN { printf "%.6g", 0.002 * sqrt(b / 32) }')
  echo "=== Running with batch=$batch, max_lr=$max_lr ==="
  TORCH_LOGS="recompiles" uv run --env-file .env python cs336_basics/train.py \
    --data.train-path=out/TinyStoriesV2-GPT4-train.bin \
    --data.eval-path=out/TinyStoriesV2-GPT4-valid.bin \
    --model.vocab-size=10000 \
    --notes="batch test" \
    --tags "batch_speed_compiled3" "batch=$batch" \
    --train.wandb-log-steps=20 \
    --train.checkpoint-steps=0.2 \
    --train.total-token-processed=65536000 \
    --train.batch-size=$batch \
    --train.max-lr=$max_lr \
    --train.min-lr=0.00003
done