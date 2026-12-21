$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$MLFLOW_URI = if ($env:MLFLOW_TRACKING_URI) { $env:MLFLOW_TRACKING_URI } else { "http://localhost:5001" }
$MODEL_NAME = if ($env:MLFLOW_MODEL_NAME) { $env:MLFLOW_MODEL_NAME } else { "parking-models" }
$F1_GATE = if ($env:F1_GATE) { $env:F1_GATE } else { "0.80" }
$MANIFEST_PATH = if ($env:MANIFEST_PATH) { $env:MANIFEST_PATH } else { "models_training/dataset/manifest.json" }
$CNN_WEIGHTS = if ($env:CNN_WEIGHTS) { $env:CNN_WEIGHTS } else { "models_training/artifacts/parking_cnn_best.pt" }

Write-Host "=== 1/5 Checking .env configuration ==="
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
}

Write-Host "=== 2/5 Installing Python environment (uv sync) ==="
uv sync --extra vision --extra desktop

Write-Host "=== 3/5 Building Docker images and starting core services ==="
docker compose build
docker compose up -d

Write-Host "Waiting for MLflow ($MLFLOW_URI) and FastAPI (http://localhost:8000/health)..."
Start-Sleep -Seconds 30

Write-Host "=== 4/5 Creating dataset & manifest.json ==="
uv run build-dataset `
  --video data/videos/default/sample.mp4 `
  --mask data/videos/default/mask.png `
  --out-dir models_training/dataset `
  --num-frames 10

Write-Host "=== 5/5 Uploading all 3 models to MLflow (CNN marked @champion by default) ==="
uv run evaluate-models `
  --manifest $MANIFEST_PATH `
  --predictor yolo `
  --model yolov8n.pt `
  --f1-gate $F1_GATE `
  --tracking-uri $MLFLOW_URI `
  --model-name $MODEL_NAME `
  --tag "yolov8n-cctv" `
  --register-always `
  --no-champion | Out-Null

uv run evaluate-models `
  --manifest $MANIFEST_PATH `
  --predictor yolo `
  --model yolov8n-obb.pt `
  --f1-gate $F1_GATE `
  --tracking-uri $MLFLOW_URI `
  --model-name $MODEL_NAME `
  --tag "yolov8n-obb" `
  --register-always `
  --no-champion | Out-Null

uv run evaluate-models `
  --manifest $MANIFEST_PATH `
  --predictor cnn `
  --model $CNN_WEIGHTS `
  --f1-gate $F1_GATE `
  --tracking-uri $MLFLOW_URI `
  --model-name $MODEL_NAME `
  --tag "parking-cnn" `
  --register-always `
  --champion | Out-Null

Write-Host ""
Write-Host "Setup complete! Start the desktop app with: uv run start-app"
