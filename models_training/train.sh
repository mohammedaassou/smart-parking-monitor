uv run python -m models_training.train \
  --data-dir data_ \
  --epochs 10 \
  --batch-size 32 \
  --out models_training/artifacts/parking_cnn_retrained.pt