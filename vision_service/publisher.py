from datetime import datetime
import json
import logging
import uuid

import paho.mqtt.client as mqtt

logger = logging.getLogger(__name__)


class MQTTPublisher:
    """Publishes spot observations to MQTT with automatic reconnect (R4, R12)."""

    def __init__(self, host: str, port: int, topic_prefix: str = "parking", parking_id: int = 1) -> None:
        self.host = host
        self.port = port
        self.topic_prefix = topic_prefix
        self.parking_id = parking_id
        self._client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="smart-parking-vision")
        self._client.reconnect_delay_set(min_delay=1, max_delay=10)
        self._connected = False

    def connect(self) -> None:
        if self._connected:
            return
        self._client.connect_async(self.host, self.port, keepalive=30)
        self._client.loop_start()
        self._connected = True

    def publish_observation(
        self,
        spot_id: str,
        state: str,
        observed_at: datetime,
        session_id: uuid.UUID,
        confidence: float | None = None,
        video_time_sec: float | None = None,
    ) -> None:
        topic = f"{self.topic_prefix}/{self.parking_id}/spots/{spot_id}/state"
        payload = {
            "spot_id": spot_id,
            "state": state,
            "confidence": confidence,
            "video_time_sec": video_time_sec,
            "observed_at": observed_at.isoformat(),
            "session_id": str(session_id),
        }
        self._client.publish(topic, json.dumps(payload), qos=1)

    def close(self) -> None:
        if self._connected:
            self._client.loop_stop()
            self._client.disconnect()
            self._connected = False
