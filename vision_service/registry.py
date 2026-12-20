"""Load @champion model (YOLOPredictor or CNNPredictor) from MLflow."""
import logging
from pathlib import Path

from vision_service.cnn_predictor import CNNPredictor
from vision_service.config import VisionSettings
from vision_service.predictors import SpotPredictor, YOLOPredictor

logger = logging.getLogger(__name__)


# Renvoie le chemin des poids et le type de prédicteur à créer.
def resolve_weights_from_mlflow(
    tracking_uri: str,
    model_name: str,
    alias: str,
    fallback_path: str,
) -> tuple[str, str]:
    """Download `@champion` `.pt` weights from MLflow over HTTP and return `(path, predictor_type)`."""
    # Un des deux réglages manquants suffit pour passer directement au modèle local.
    if not tracking_uri or not model_name:
        # La solution de secours locale utilise YOLO.
        return fallback_path, "yolo"

    # L’import est placé après le cas local, qui n’a pas besoin de MLflow.
    try:
        import mlflow
        from mlflow.exceptions import MlflowException
        from mlflow.tracking import MlflowClient
    # Si MLflow ne peut pas être importé, revient aux poids disponibles localement.
    except ImportError as exc:
        logger.info("MLflow unavailable (%s); using local weights %s", exc, fallback_path)
        return fallback_path, "yolo"

    # Recherche la version désignée dans le registre avant de télécharger ses poids.
    try:
        # Indique au client et aux fonctions de téléchargement quel serveur utiliser.
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri)
        # Traduit un alias comme champion en une version précise du modèle.
        mv = client.get_model_version_by_alias(model_name, alias)
        # Suppose un modèle YOLO si l’expérience ne précise pas son type.
        predictor_type = "yolo"
        # Quand la version est associée à une expérience, lit son paramètre predictor_type.
        if mv.run_id:
            run = client.get_run(mv.run_id)
            predictor_type = run.data.params.get("predictor_type", "yolo")
        # Télécharge sur disque les fichiers rattachés à la version du modèle.
        local_dir = mlflow.artifacts.download_artifacts(artifact_uri=mv.source)
        # Parcourt le dossier téléchargé pour trouver les fichiers de poids.
        pt_files = list(Path(local_dir).rglob("*.pt"))
        # Le premier fichier trouvé est le chemin transmis au constructeur.
        if pt_files:
            logger.info("Loaded @%s (%s) weights for '%s' from MLflow: %s", alias, predictor_type, model_name, pt_files[0])
            return str(pt_files[0]), predictor_type
    # Journalise l’échec du chargement MLflow avant de revenir au fichier local.
    except (MlflowException, OSError, ValueError, RuntimeError) as exc:
        logger.info("MLflow @%s unavailable (%s); using local weights %s", alias, exc, fallback_path)
    # Ce retour couvre les erreurs prévues et le cas où aucun fichier .pt n’a été trouvé.
    return fallback_path, "yolo"


# Charge un prédicteur prêt à recevoir les images de la vidéo.
def load_predictor(cfg: VisionSettings) -> SpotPredictor:
    """Resolve @champion (CNN or YOLO, or fallback YOLO weights) behind SpotPredictor."""
    # Récupère à la fois le fichier à charger et le type de prédicteur à créer.
    resolved_path, predictor_type = resolve_weights_from_mlflow(
        tracking_uri=cfg.mlflow_tracking_uri,
        model_name=cfg.mlflow_model_name,
        alias=cfg.mlflow_model_alias,
        fallback_path=cfg.yolo_model_path,
    )
    # Permet de vérifier dans les logs quel modèle sera utilisé.
    logger.info("Using %s predictor with weights: %s", predictor_type, resolved_path)
    # Les poids d’un CNN se chargent avec le classifieur de vignettes.
    if predictor_type == "cnn":
        return CNNPredictor(model_path=resolved_path)
    # Le détecteur YOLO reçoit les réglages de détection et de comparaison des places.
    return YOLOPredictor(
        model_path=resolved_path,
        conf_threshold=cfg.conf_threshold,
        iou_threshold=cfg.iou_threshold,
        overlap_mode=cfg.overlap_mode,
        imgsz=cfg.yolo_imgsz,
    )
