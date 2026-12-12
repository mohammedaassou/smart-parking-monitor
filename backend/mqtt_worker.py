from datetime import datetime, timezone
import json
import logging
import threading
import uuid

import paho.mqtt.client as mqtt
from sqlalchemy import select

from backend.alerts import AlertEngine
from backend.config import get_settings
import backend.db as db_module
from backend.live_state import LiveStateStore, live_store
from backend.models import Observation, Spot
from backend.repository import DEFAULT_PARKING_ID, ParkingRepository

logger = logging.getLogger(__name__)


def process_observation_payload(
    payload: dict,
    store: LiveStateStore,
    alert_engine: AlertEngine,
    session_factory=None,
) -> dict | None:
    """Persist unmodified observation (R4, R6), update live state, and evaluate alerts."""
    spot_id = str(payload.get("spot_id", "")).strip()
    state = str(payload.get("state", "")).strip()
    if not spot_id or state not in {"occupied", "vacant", "unknown"}:
        return None

    observed_raw = payload.get("observed_at") or payload.get("timestamp")
    observed_at = (
        datetime.fromisoformat(str(observed_raw).replace("Z", "+00:00"))
        if observed_raw
        else datetime.now(timezone.utc)
    )
    session_raw = payload.get("session_id")
    session_uuid = uuid.UUID(str(session_raw)) if session_raw else uuid.uuid4()
    confidence = payload.get("confidence")
    video_time_sec = payload.get("video_time_sec")

    factory = session_factory or db_module.SessionLocal
    with factory() as db:
        spot = db.scalar(
            select(Spot).where(Spot.parking_id == DEFAULT_PARKING_ID, Spot.spot_id == spot_id)
        )
        if spot is None:
            logger.warning("Ignoring observation for unknown spot_id=%s", spot_id)
            return None

        db.add(
            Observation(
                spot_pk=spot.id,
                session_id=session_uuid,
                state=state,
                confidence=float(confidence) if confidence is not None else None,
                video_time_sec=float(video_time_sec) if video_time_sec is not None else None,
                observed_at=observed_at,
                processed_at=datetime.now(timezone.utc),
            )
        )
        db.commit()

        snapshot = store.update_observation(
            spot_id=spot_id,
            state=state,
            confidence=float(confidence) if confidence is not None else None,
            video_time_sec=float(video_time_sec) if video_time_sec is not None else None,
            observed_at=observed_at.isoformat(),
        )

        _, rule = ParkingRepository(db).get_settings(DEFAULT_PARKING_ID)
        alert_engine.evaluate(db, rule, snapshot)
        return snapshot


class MQTTConsumerWorker:
    """Subscribes to parking/+/spots/+/state with automatic reconnect (R4, R12)."""

    def __init__(self, store: LiveStateStore = live_store) -> None:
        settings = get_settings()
        self.host = settings.mqtt_host
        self.port = settings.mqtt_port
        self.topic = f"{settings.mqtt_topic_prefix}/+/spots/+/state"
        self.store = store
        self.alert_engine = AlertEngine(store)
        self._client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="smart-parking-backend")
        self._client.on_connect = self._on_connect
        self._client.on_message = self._on_message
        self._client.reconnect_delay_set(min_delay=1, max_delay=10)
        self._thread: threading.Thread | None = None

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        logger.info("MQTT connected (%s), subscribing to %s", reason_code, self.topic)
        client.subscribe(self.topic, qos=1)

    def _on_message(self, client, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
            process_observation_payload(payload, self.store, self.alert_engine)
        except Exception as exc:
            logger.exception("Error processing MQTT observation: %s", exc)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return

        def _run():
            try:
                self._client.connect_async(self.host, self.port, keepalive=30)
                self._client.loop_forever(retry_first_connection=True)
            except Exception as exc:
                logger.warning("MQTT consumer loop exited: %s", exc)

        self._thread = threading.Thread(target=_run, daemon=True, name="mqtt-consumer")
        self._thread.start()

    def stop(self) -> None:
        try:
            self._client.disconnect()
        except Exception:
            pass
