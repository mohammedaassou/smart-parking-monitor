import json
import logging
import uuid
from datetime import datetime

import paho.mqtt.client as mqtt

logger = logging.getLogger(__name__)


class MQTTPublisher:
    """Publishes spot observations to MQTT with automatic reconnect (R4, R12)."""

    # Set up the broker address, parking topic, and reconnect delay.
    def __init__(self, host: str, port: int, topic_prefix: str = "parking", parking_id: int = 1) -> None:
        # Mémorise le serveur et le port où le broker attend les connexions.
        self.host = host
        self.port = port
        # Le préfixe et l’identifiant du parking font partie du nom du canal.
        self.topic_prefix = topic_prefix
        self.parking_id = parking_id
        # Paho est le client qui parle MQTT. VERSION2 choisit la version de ses callbacks.
        self._client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="smart-parking-vision")
        # Les reconnexions sont espacées de une à dix secondes.
        self._client.reconnect_delay_set(min_delay=1, max_delay=10)
        # Ce marqueur indique si le démarrage de la boucle réseau a déjà été demandé.
        self._connected = False

    # Start the MQTT connection in the background so it can reconnect on its own.
    def connect(self) -> None:
        # Évite de lancer une deuxième boucle réseau sur le même client.
        if self._connected:
            return
        # Planifie la connexion sans bloquer la lecture vidéo.
        self._client.connect_async(self.host, self.port, keepalive=30)
        # La boucle réseau exécute la connexion et continue à gérer les échanges.
        self._client.loop_start()
        # Marque le client comme démarré sans attendre l’accusé de connexion du broker.
        self._connected = True

    # Send one spot's state, confidence, session, and timestamps as JSON.
    def publish_observation(
        self,
        spot_id: str,
        state: str,
        observed_at: datetime,
        session_id: uuid.UUID,
        confidence: float | None = None,
        video_time_sec: float | None = None,
    ) -> None:
        # Exemple de canal pour la place P-09 du parking 1 : parking/1/spots/P-09/state.
        topic = f"{self.topic_prefix}/{self.parking_id}/spots/{spot_id}/state"
        # Rassemble le résultat d’une seule place et les informations qui permettent de le dater.
        payload = {
            "spot_id": spot_id,
            "state": state,
            "confidence": confidence,
            # Position dans le clip, même si le service le lit aujourd’hui.
            "video_time_sec": video_time_sec,
            # Transforme la date UTC en texte pour le message JSON.
            "observed_at": observed_at.isoformat(),
            # Transforme l’UUID de l’exécution en texte pour le message JSON.
            "session_id": str(session_id),
        }
        # Sérialise le message. QoS 1 demande un accusé de réception MQTT.
        self._client.publish(topic, json.dumps(payload), qos=1)

    # Stop the MQTT background loop and disconnect from the broker.
    def close(self) -> None:
        # Ferme uniquement un client dont la boucle réseau a été démarrée.
        if self._connected:
            # Arrête la boucle en arrière-plan avant de fermer la connexion.
            self._client.loop_stop()
            self._client.disconnect()
            # Remet le marqueur à zéro après la fermeture.
            self._connected = False
