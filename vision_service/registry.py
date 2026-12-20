"""Load @champion model (YOLOPredictor or CNNPredictor) from MLflow."""
import logging
from pathlib import Path

from vision_service.cnn_predictor import CNNPredictor
from vision_service.config import VisionSettings
from vision_service.predictors import SpotPredictor, YOLOPredictor

logger = logging.getLogger(__name__)


def resolve_weights_from_mlflow(
    tracking_uri: str,
    model_name: str,
    alias: str,
    fallback_path: str,
) -> tuple[str, str]:
    """Download `@champion` `.pt` weights from MLflow over HTTP and return `(path, predictor_type)`."""
    if not tracking_uri or not model_name:
        return fallback_path, "yolo"

    try:
        import mlflow
        from mlflow.exceptions import MlflowException
        from mlflow.tracking import MlflowClient
    except ImportError as exc:
        logger.info("MLflow unavailable (%s); using local weights %s", exc, fallback_path)
        return fallback_path, "yolo"

    try:
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri)
        mv = client.get_model_version_by_alias(model_name, alias)
        predictor_type = "yolo"
        if mv.run_id:
            run = client.get_run(mv.run_id)
            predictor_type = run.data.params.get("predictor_type", "yolo")
        local_dir = mlflow.artifacts.download_artifacts(artifact_uri=mv.source)
        pt_files = list(Path(local_dir).rglob("*.pt"))
        if pt_files:
            logger.info("Loaded @%s (%s) weights for '%s' from MLflow: %s", alias, predictor_type, model_name, pt_files[0])
            return str(pt_files[0]), predictor_type
    except (MlflowException, OSError, ValueError, RuntimeError) as exc:
        logger.info("MLflow @%s unavailable (%s); using local weights %s", alias, exc, fallback_path)
    return fallback_path, "yolo"


def load_predictor(cfg: VisionSettings) -> SpotPredictor:
    """Resolve @champion (CNN or YOLO, or fallback YOLO weights) behind SpotPredictor."""
    resolved_path, predictor_type = resolve_weights_from_mlflow(
        tracking_uri=cfg.mlflow_tracking_uri,
        model_name=cfg.mlflow_model_name,
        alias=cfg.mlflow_model_alias,
        fallback_path=cfg.yolo_model_path,
    )
    logger.info("Using %s predictor with weights: %s", predictor_type, resolved_path)
    if predictor_type == "cnn":
        return CNNPredictor(model_path=resolved_path)
    return YOLOPredictor(
        model_path=resolved_path,
        conf_threshold=cfg.conf_threshold,
        iou_threshold=cfg.iou_threshold,
        overlap_mode=cfg.overlap_mode,
        imgsz=cfg.yolo_imgsz,
    )
