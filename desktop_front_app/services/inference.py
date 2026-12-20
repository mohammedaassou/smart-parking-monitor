"""Background SpotPredictor + MQTT publishing worker for desktop_front_app."""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from paho.mqtt import MQTTException

from desktop_front_app.state import AppState, spots_to_zones
from vision_service.config import VisionSettings
from vision_service.predictors import SpotPredictor
from vision_service.publisher import MQTTPublisher
from vision_service.registry import load_predictor

logger = logging.getLogger(__name__)


def format_model_label(cfg: VisionSettings, predictor: SpotPredictor) -> str:
    """Format a concise UI label indicating whether MLflow @champion or fallback weights loaded."""
    loaded_path = str(getattr(predictor, "model_path", ""))
    if cfg.mlflow_tracking_uri and cfg.mlflow_model_name and loaded_path != cfg.yolo_model_path:
        return f"{cfg.mlflow_model_name}@{cfg.mlflow_model_alias}"
    return f"Fallback ({Path(loaded_path or cfg.yolo_model_path).name})"


class LiveInferenceService:
    """Loads the single `@champion` predictor via `vision_service.registry` and runs in background."""

    def __init__(
        self,
        cfg: VisionSettings,
        state: AppState,
        on_status: Callable[[str], None] | None = None,
        mqtt_interval_sec: float = 2.0,
    ) -> None:
        """Initialize MQTT client and model state so background inference runs decoupled from UI."""
        self.cfg = cfg
        self.state = state
        self.on_status = on_status
        self.mqtt_interval_sec = max(0.0, float(mqtt_interval_sec))
        self.publisher = MQTTPublisher(cfg.mqtt_host, cfg.mqtt_port, cfg.mqtt_topic_prefix)
        self._predictor: SpotPredictor | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_mqtt_publish: float = 0.0

    def _notify_status(self, message: str) -> None:
        """Store and forward model status consistently without repeating callback guards."""
        with self.state.lock:
            self.state.status_text = message
        if self.on_status:
            self.on_status(message)

    def connect_mqtt(self) -> bool:
        """Connect MQTT publisher asynchronously so offline usage falls back cleanly without blocking."""
        try:
            self.publisher.connect()
            with self.state.lock:
                self.state.mqtt_connected = True
            return True
        except (MQTTException, OSError, ValueError) as exc:
            logger.warning("MQTT connection deferred (%s)", exc)
            with self.state.lock:
                self.state.mqtt_connected = False
            return False

    def load_champion_async(self) -> None:
        """Load the MLflow `@champion` predictor via `vision_service` off the UI thread."""
        target = f"{self.cfg.mlflow_model_name}@{self.cfg.mlflow_model_alias}"
        with self.state.lock:
            self.state.model_label = target
        self._last_mqtt_publish = 0.0
        self._notify_status(f"Loading {target}...")

        def _load() -> None:
            """Resolve `@champion` weights from MLflow (or fallback) and swap atomically."""
            try:
                predictor = load_predictor(self.cfg)
                label = format_model_label(self.cfg, predictor)
                with self.state.lock:
                    self._predictor = predictor
                    self.state.model_label = label
                    self.state.detections = None
                self._notify_status(f"Active: {label}")
            except Exception as exc:
                logger.exception("Failed loading @champion model")
                self._notify_status(f"Load error: {exc}")

        threading.Thread(target=_load, daemon=True).start()

    def run_once(self) -> bool:
        """Execute a single inference pass over the latest frame; returns True if predicted."""
        with self.state.lock:
            frame = None if self.state.latest_frame is None else self.state.latest_frame.copy()
            vsec = self.state.video_time_sec
            zones = spots_to_zones(self.state.spots)
            predictor = self._predictor
            mqtt_on = self.state.mqtt_enabled and self.state.mqtt_connected
            model_name = self.state.model_label

        if frame is None or not zones or predictor is None:
            return False

        t0 = time.monotonic()
        preds = predictor.predict(frame, zones)
        elapsed_ms = int((time.monotonic() - t0) * 1000)

        new_states = {p.spot_id: p.state for p in preds}
        dets = getattr(predictor, "last_detections", None)
        status = f"{model_name} ({elapsed_ms} ms/frame)"
        with self.state.lock:
            self.state.spot_states = new_states
            self.state.detections = dets
            self.state.inference_ms = elapsed_ms

        now_mono = time.monotonic()
        if mqtt_on and (now_mono - self._last_mqtt_publish) >= self.mqtt_interval_sec:
            self._last_mqtt_publish = now_mono
            now = datetime.now(timezone.utc)
            for pred in preds:
                self.publisher.publish_observation(
                    spot_id=pred.spot_id,
                    state=pred.state,
                    observed_at=now,
                    session_id=self.state.session_id,
                    confidence=pred.confidence,
                    video_time_sec=round(vsec, 3),
                )

        self._notify_status(status)
        return True

    def start(self) -> None:
        """Start the single background inference worker so frames never block the UI thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        """Run predictions rapidly while letting run_once pace full MQTT snapshots."""
        while not self._stop_event.is_set():
            did_work = self.run_once()
            time.sleep(0.06 if did_work else 0.10)

    def stop(self) -> None:
        """Signal worker termination and disconnect MQTT gracefully on logout or exit."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        self.publisher.close()
        with self.state.lock:
            self.state.mqtt_connected = False
