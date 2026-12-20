from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


# Pydantic lit les réglages depuis l’environnement ou le fichier .env et contrôle leurs types.
class VisionSettings(BaseSettings):
    """Configuration for vision-service loaded from environment variables or .env."""

    # Ignore les autres clés du .env partagé avec le backend et les autres services.
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Indique si OpenCV reçoit un fichier MP4 ou une adresse de flux.
    video_source_type: Literal["mp4", "rtsp", "http"] = "mp4"
    # Chemin du fichier dans le conteneur par défaut.
    video_source_uri: str = "/data/videos/video.mp4"

    # Poids YOLO chargés si le modèle vient du disque local.
    yolo_model_path: str = "yolov8n-obb.pt"
    # Taille demandée à YOLO pour l’analyse de l’image.
    yolo_imgsz: int = 1280
    conf_threshold: float = 0.20 # Is YOLO confident enough to keep this vehicle detection?
    iou_threshold: float = 0.25 # 	Does that vehicle overlap the parking spot enough to mark the spot occupied?
    # Choisit la formule du score de chevauchement.
    overlap_mode: Literal["iou", "spot_cover"] = "iou"
    # Analyse une image tous les quinze numéros par défaut.
    frame_step: int = 15

    # Active ou désactive l’écriture de la vidéo annotée.
    save_annotated_video: bool = False
    # Chemin du résultat quand l’export est activé.
    annotated_video_path: str = "/data/videos/output_annotated.mp4"

    # Adresse utilisée pour lire et synchroniser les contours des places.
    backend_api_url: str = "http://localhost:8000"
    # Identifiants utilisés pour demander un jeton avant une modification des places.
    admin_username: str = "admin"
    admin_password: str = "change_me_admin_pass"

    # Adresse du broker MQTT et préfixe des canaux de publication.
    mqtt_host: str = "localhost"
    mqtt_port: int = 1883
    mqtt_topic_prefix: str = "parking"

    # Adresse du serveur qui donne accès au registre de modèles.
    mlflow_tracking_uri: str = "http://localhost:5001"
    # Nom du modèle enregistré et alias de la version à charger.
    mlflow_model_name: str = "parking-models"
    mlflow_model_alias: str = "champion"


# Read the environment and .env once, then reuse those settings.
# Après le premier appel, réutilise la configuration dans le même processus.
@lru_cache
def get_vision_settings() -> VisionSettings:
    # Construit l’objet à partir des réglages disponibles et des valeurs par défaut.
    return VisionSettings()
