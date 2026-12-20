from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class VisionSettings(BaseSettings):
    """Configuration for vision-service loaded from environment variables or .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    video_source_type: Literal["mp4", "rtsp", "http"] = "mp4"
    video_source_uri: str = "/data/videos/sample.mp4"

    yolo_model_path: str = "yolov8n-obb.pt"
    yolo_imgsz: int = 1280
    conf_threshold: float = 0.20
    iou_threshold: float = 0.25
    overlap_mode: Literal["iou", "spot_cover"] = "iou"
    frame_step: int = 15

    save_annotated_video: bool = False
    annotated_video_path: str = "/data/videos/output_annotated.mp4"

    backend_api_url: str = "http://localhost:8000"
    admin_username: str = "admin"
    admin_password: str = "change_me_admin_pass"

    mqtt_host: str = "localhost"
    mqtt_port: int = 1883
    mqtt_topic_prefix: str = "parking"

    mlflow_tracking_uri: str = "http://localhost:5001"
    mlflow_model_name: str = "parking-models"
    mlflow_model_alias: str = "champion"


# Read the environment and .env once, then reuse those settings.
@lru_cache
def get_vision_settings() -> VisionSettings:
    return VisionSettings()
