"""Vision service loop: Capture MP4 -> @champion SpotPredictor -> MQTT + optional MP4 export."""
import json
import logging
import time
import uuid
from pathlib import Path

import httpx
from paho.mqtt import MQTTException

from vision_service.annotator import AnnotatedVideoWriter, FrameAnnotator
from vision_service.capture import StreamCapture
from vision_service.config import get_vision_settings
from vision_service.predictors import SpotZone
from vision_service.publisher import MQTTPublisher
from vision_service.registry import load_predictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


# Use backend spot zones when available, otherwise try the local spots.json.
def fetch_spots(http_client: httpx.Client, backend_url: str, fallback_dir: Path | None = None) -> list[SpotZone]:
    """Fetch active spot zones from backend API, falling back to local spots.json if needed."""
    resp = http_client.get(f"{backend_url.rstrip('/')}/api/spots", timeout=5.0)
    resp.raise_for_status()
    items = resp.json()
    if items:
        return [SpotZone(spot_id=s["spot_id"], polygon=s["polygon"]) for s in items]


    if fallback_dir is not None:
        local_spots = fallback_dir / "spots.json"
        if local_spots.is_file():
            raw = json.loads(local_spots.read_text(encoding="utf-8"))
            items = raw["spots"] if isinstance(raw, dict) and "spots" in raw else raw
            return [SpotZone(spot_id=s["spot_id"], polygon=s["polygon"]) for s in items]
    return []


# Tie together capture, prediction, MQTT publishing, and optional video export.
def run_service() -> None:
    cfg = get_vision_settings()
    session_id = uuid.uuid4()

    predictor = load_predictor(cfg)
    annotator = FrameAnnotator()
    publisher = MQTTPublisher(cfg.mqtt_host, cfg.mqtt_port, cfg.mqtt_topic_prefix)
    publisher.connect()

    http_client = httpx.Client(timeout=5.0)
    spots: list[SpotZone] = []
    last_spots_refresh = 0.0
    last_mqtt_publish = 0.0
    video_writer = (
        AnnotatedVideoWriter(cfg.annotated_video_path) if cfg.save_annotated_video else None
    )
    prev_video_time = -1.0

    try:
        while True:
            video_path = Path(cfg.video_source_uri)
            if cfg.video_source_type == "mp4" and not video_path.is_file():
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
                        fetched = fetch_spots(http_client, cfg.backend_api_url, fallback_dir=video_path.parent)
                        if fetched or not spots:
                            spots = fetched
                        last_spots_refresh = now

                    preds = predictor.predict(packet.frame, spots)
                    if (now - last_mqtt_publish) >= 2.0:
                        last_mqtt_publish = now
                        for pred in preds:
                            publisher.publish_observation(
                                spot_id=pred.spot_id,
                                state=pred.state,
                                observed_at=packet.observed_at,
                                session_id=session_id,
                                confidence=pred.confidence,
                                video_time_sec=packet.video_time_sec,
                            )

                    # Export one complete annotated pass when SAVE_ANNOTATED_VIDEO=true
                    if video_writer is not None:
                        vtime = packet.video_time_sec or 0.0
                        if prev_video_time >= 0 and vtime < prev_video_time:
                            video_writer.close()
                            video_writer = None
                            logger.info("Finished writing annotated video: %s", cfg.annotated_video_path)
                        else:
                            states = {p.spot_id: p.state for p in preds}
                            detections = getattr(predictor, "last_detections", None)
                            annotated = annotator.annotate(packet.frame, spots, states, detections)
                            video_writer.write(annotated)
                            prev_video_time = vtime

                    time.sleep(0.25)
            except (httpx.HTTPError, MQTTException, OSError, RuntimeError, ValueError) as exc:
                logger.warning("Capture loop interrupted (%s), retrying in 3s...", exc)
                time.sleep(3.0)
    finally:
        if video_writer is not None:
            video_writer.close()
        publisher.close()
        http_client.close()


if __name__ == "__main__":
    run_service()
