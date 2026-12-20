"""Load @champion YOLO weights from MLflow and build YOLOPredictor."""
import logging
from pathlib import Path

from vision_service.config import VisionSettings
from vision_service.predictors import SpotPredictor, YOLOPredictor

logger = logging.getLogger(__name__)


def resolve_weights_from_mlflow(
    tracking_uri: str,
    model_name: str,
    alias: str,
    fallback_path: str,
) -> str:
    """Download registered @champion .pt weights from MLflow over HTTP, else use fallback."""
    if not tracking_uri or not model_name:
        return fallback_path

    try:
        import mlflow
        from mlflow.exceptions import MlflowException
        from mlflow.tracking import MlflowClient
    except ImportError as exc:
        logger.info("MLflow unavailable (%s); using local weights %s", exc, fallback_path)
        return fallback_path

    try:
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri)
        mv = client.get_model_version_by_alias(model_name, alias)
        local_dir = mlflow.artifacts.download_artifacts(artifact_uri=mv.source)
        pt_files = list(Path(local_dir).rglob("*.pt"))
        if pt_files:
            logger.info("Loaded @%s weights for '%s' from MLflow: %s", alias, model_name, pt_files[0])
            return str(pt_files[0])
    except (MlflowException, OSError, ValueError, RuntimeError) as exc:
        logger.info("MLflow @%s unavailable (%s); using local weights %s", alias, exc, fallback_path)
    return fallback_path


def load_predictor(cfg: VisionSettings) -> SpotPredictor:
    """Resolve @champion (or fallback YOLO weights) and return YOLOPredictor."""
    resolved_path = resolve_weights_from_mlflow(
        tracking_uri=cfg.mlflow_tracking_uri,
        model_name=cfg.mlflow_model_name,
        alias=cfg.mlflow_model_alias,
        fallback_path=cfg.yolo_model_path,
    )
    logger.info("Using YOLOPredictor with weights: %s", resolved_path)
    return YOLOPredictor(
        model_path=resolved_path,
        conf_threshold=cfg.conf_threshold,
        iou_threshold=cfg.iou_threshold,
        overlap_mode=cfg.overlap_mode,
        imgsz=cfg.yolo_imgsz,
    )
