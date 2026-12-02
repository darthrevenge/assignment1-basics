for batch in 384 256 192 128 96 64 32 16; do
  for base_lr in 0.001 0.002 0.004; do
    max_lr=$(awk -v b="$batch" -v base="$base_lr" 'BEGIN { printf "%.6g", base * sqrt(b / 32) }')
    echo "=== Running with batch=$batch, base_lr=$base_lr, max_lr=$max_lr ==="
    TORCH_LOGS="recompiles" uv run --env-file .env python cs336_basics/train.py \
      --data.train-path=out/TinyStoriesV2-GPT4-train.bin \
      --data.eval-path=out/TinyStoriesV2-GPT4-valid.bin \
      --model.vocab-size=10000 \
      --notes="batch test" \
      --tags "sweep_best" "batch=$batch" "max_lr=$max_lr" \
      --train.wandb-log-steps=20 \
      --train.checkpoint-steps=0.2 \
      --train.total-token-processed=327680000 \
      --train.batch-size=$batch \
      --train.max-lr=$max_lr \
      --train.min-lr=0.00003
  done
done