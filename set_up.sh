#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

MLFLOW_URI="${MLFLOW_TRACKING_URI:-http://localhost:5001}"
MODEL_NAME="${MLFLOW_MODEL_NAME:-parking-models}"
F1_GATE="${F1_GATE:-0.80}"
MANIFEST_PATH="${MANIFEST_PATH:-models_training/dataset/manifest.json}"
CNN_WEIGHTS="${CNN_WEIGHTS:-models_training/artifacts/parking_cnn_best.pt}"

echo "=== 1/6 Checking .env configuration ==="
test -f .env || cp .env.example .env

echo "=== 2/6 Installing Python environment (uv sync) ==="
uv sync --extra vision --extra desktop

echo "=== 3/6 Building Docker images and starting core services ==="
docker compose build
docker compose up -d postgres mosquitto mlflow grafana backend-api

echo "Waiting for MLflow (${MLFLOW_URI}) and FastAPI (http://localhost:8000/health)..."
for _ in $(seq 1 30); do
  if curl -fsS "${MLFLOW_URI}/" >/dev/null 2>&1 && curl -fsS "http://localhost:8000/health" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
curl -fsS "${MLFLOW_URI}/" >/dev/null 2>&1 || { echo "MLflow failed to become ready at ${MLFLOW_URI}" >&2; exit 1; }
curl -fsS "http://localhost:8000/health" >/dev/null 2>&1 || { echo "FastAPI failed to become ready on :8000" >&2; exit 1; }

echo "=== 4/6 Creating dataset & manifest.json ==="
uv run build:dataset \
  --video data/videos/default/sample.mp4 \
  --mask data/videos/default/mask.png \
  --out-dir models_training/dataset \
  --num-frames 10


echo "=== 6/6 Uploading all 3 models to MLflow (CNN marked @champion by default) ==="
uv run evaluate:models \
  --manifest "${MANIFEST_PATH}" \
  --predictor yolo \
  --model yolov8n.pt \
  --f1-gate "${F1_GATE}" \
  --tracking-uri "${MLFLOW_URI}" \
  --model-name "${MODEL_NAME}" \
  --tag "yolov8n-cctv" \
  --register-always \
  --no-champion

uv run evaluate:models \
  --manifest "${MANIFEST_PATH}" \
  --predictor yolo \
  --model yolov8n-obb.pt \
  --f1-gate "${F1_GATE}" \
  --tracking-uri "${MLFLOW_URI}" \
  --model-name "${MODEL_NAME}" \
  --tag "yolov8n-obb" \
  --register-always \
  --no-champion > /dev/null

uv run evaluate:models \
  --manifest "${MANIFEST_PATH}" \
  --predictor cnn \
  --model "${CNN_WEIGHTS}" \
  --f1-gate "${F1_GATE}" \
  --tracking-uri "${MLFLOW_URI}" \
  --model-name "${MODEL_NAME}" \
  --tag "parking-cnn" \
  --register-always \
  --champion > /dev/null

echo ""
echo "Setup complete! Uploaded 3 models to MLflow ('${MODEL_NAME}') with ParkingCNN as @champion."
echo "Start the desktop monitor with:"
echo "  uv run start:app --video data/videos/angled_lot/parking_cctv.mp4"
