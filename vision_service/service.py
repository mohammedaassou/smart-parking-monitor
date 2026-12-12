"""Long-running vision-service loop: Capture -> YOLO+IoU -> Annotate -> MJPEG + MQTT."""
import logging
from pathlib import Path
import time
import uuid

import httpx

from vision_service.annotator import FrameAnnotator
from vision_service.capture import StreamCapture
from vision_service.config import get_vision_settings
from vision_service.detector import SpotZone, YOLODetector, ZoneIoUMatcher
from vision_service.publisher import MQTTPublisher

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def fetch_spots(http_client: httpx.Client, backend_url: str) -> list[SpotZone]:
    try:
        resp = http_client.get(f"{backend_url.rstrip('/')}/api/spots", timeout=5.0)
        resp.raise_for_status()
        return [SpotZone(spot_id=s["spot_id"], polygon=s["polygon"]) for s in resp.json()]
    except Exception as exc:
        logger.warning("Could not fetch spots from backend: %s", exc)
        return []


def run_service() -> None:
    cfg = get_vision_settings()
    session_id = uuid.uuid4()

    detector = YOLODetector(
        model_path=cfg.yolo_model_path,
        conf_threshold=cfg.conf_threshold,
        imgsz=cfg.yolo_imgsz,
        mlflow_tracking_uri=cfg.mlflow_tracking_uri,
        mlflow_model_name=cfg.mlflow_model_name,
        mlflow_model_alias=cfg.mlflow_model_alias,
    )
    matcher = ZoneIoUMatcher(iou_threshold=cfg.iou_threshold, overlap_mode=cfg.overlap_mode)
    annotator = FrameAnnotator()
    publisher = MQTTPublisher(cfg.mqtt_host, cfg.mqtt_port, cfg.mqtt_topic_prefix)
    publisher.connect()

    http_client = httpx.Client(timeout=5.0)
    spots: list[SpotZone] = []
    last_spots_refresh = 0.0

    try:
        while True:
            if cfg.video_source_type == "mp4" and not Path(cfg.video_source_uri).is_file():
                logger.info("Waiting for video file at %s...", cfg.video_source_uri)
                time.sleep(5.0)
                continue

            capture = StreamCapture(
                source_uri=cfg.video_source_uri,
                source_type=cfg.video_source_type,
                frame_step=cfg.frame_step,
            )
            try:
                for packet in capture.iter_frames(loop_mp4=True):
                    now = time.monotonic()
                    if now - last_spots_refresh >= 5.0:
                        fetched = fetch_spots(http_client, cfg.backend_api_url)
                        if fetched or not spots:
                            spots = fetched
                        last_spots_refresh = now

                    vehicles = detector.detect_vehicles(packet.frame)
                    preds = matcher.match(spots, vehicles)
                    states = {p.spot_id: p.state for p in preds}

                    for pred in preds:
                        publisher.publish_observation(
                            spot_id=pred.spot_id,
                            state=pred.state,
                            observed_at=packet.observed_at,
                            session_id=session_id,
                            confidence=pred.confidence,
                            video_time_sec=packet.video_time_sec,
                        )

                    annotated = annotator.annotate(packet.frame, spots, states, vehicles)
                    jpeg_bytes = annotator.encode_jpeg(annotated)
                    try:
                        http_client.post(
                            f"{cfg.backend_api_url.rstrip('/')}/api/internal/frame",
                            content=jpeg_bytes,
                            headers={"Content-Type": "image/jpeg"},
                        )
                    except Exception as exc:
                        logger.debug("Frame push failed: %s", exc)

                    time.sleep(0.25)
            except Exception as exc:
                logger.warning("Capture loop interrupted (%s), retrying in 3s...", exc)
                time.sleep(3.0)
    finally:
        publisher.close()
        http_client.close()


if __name__ == "__main__":
    run_service()
