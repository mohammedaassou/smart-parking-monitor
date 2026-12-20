"""Vision service loop: Capture MP4 -> @champion SpotPredictor -> MQTT + optional MP4 export."""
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
from vision_service.spot_helpers import load_spot_zones

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


# Use backend spot zones when available, otherwise try local files and seed an empty backend.
def fetch_spots(
    http_client: httpx.Client,
    backend_url: str,
    fallback_dir: Path | None = None,
    *,
    username: str = "",
    password: str = "",
) -> list[SpotZone]:
    """Fetch active spot zones from backend API, seeding local spots.json/mask.png when DB is empty."""
    # Le même chargeur sert à récupérer les contours via le backend ou depuis un fichier local.
    return load_spot_zones(
        backend_url=backend_url,
        fallback_dir=fallback_dir,
        http_client=http_client,
        username=username,
        password=password,
        sync_if_empty=bool(username and password),
    )


# Tie together capture, prediction, MQTT publishing, and optional video export.
# Point d’entrée du service. Il traite les images en boucle et publie les états des places.
def run_service() -> None:
    # Récupère le chemin vidéo, les réglages du modèle et les adresses des services.
    cfg = get_vision_settings()
    # Identifie cette exécution pour relier les observations produites ensemble.
    session_id = uuid.uuid4()

    # Charge le modèle une fois avant la boucle pour le réutiliser à chaque image.
    predictor = load_predictor(cfg)
    # Prépare l’outil qui dessinera les résultats si l’export vidéo est activé.
    annotator = FrameAnnotator()
    # Prépare le client qui enverra les observations au broker MQTT.
    publisher = MQTTPublisher(cfg.mqtt_host, cfg.mqtt_port, cfg.mqtt_topic_prefix)
    # Démarre la connexion MQTT en arrière-plan.
    publisher.connect()

    # Réutilise le même client HTTP pour les demandes de contours.
    http_client = httpx.Client(timeout=5.0)
    # Les contours arriveront au premier chargement depuis le backend ou le fichier local.
    spots: list[SpotZone] = []
    # Mémorise la dernière demande de contours pour limiter les appels HTTP.
    last_spots_refresh = 0.0
    # Mémorise le dernier envoi pour limiter la cadence des messages MQTT.
    last_mqtt_publish = 0.0
    # Crée le fichier de sortie seulement si l’export est demandé.
    video_writer = (
        AnnotatedVideoWriter(cfg.annotated_video_path) if cfg.save_annotated_video else None
    )
    # La valeur négative indique que l’export n’a encore traité aucune image.
    prev_video_time = -1.0

    # Le bloc finally fermera les ressources quand le service s’arrêtera.
    try:
        # Le service attend la source ou relance la capture après une interruption.
        while True:
            # Pour un MP4, le dossier de la vidéo sert aussi à chercher spots.json.
            video_path = Path(cfg.video_source_uri)
            # Un fichier absent peut arriver après le démarrage, par exemple via un montage Docker.
            if cfg.video_source_type == "mp4" and not video_path.is_file():
                logger.info("Waiting for video file at %s...", cfg.video_source_uri)
                # Laisse cinq secondes à la source pour apparaître avant de vérifier à nouveau.
                time.sleep(5.0)
                # Reprend au début de la boucle sans essayer d’ouvrir le fichier absent.
                continue

            # Prépare le lecteur avec la source et l’intervalle entre deux images à analyser.
            capture = StreamCapture(
                source_uri=cfg.video_source_uri,
                source_type=cfg.video_source_type,
                frame_step=cfg.frame_step,
            )
            # Les erreurs de cette capture peuvent être traitées sans arrêter tout le service.
            try:
                # Reçoit les images échantillonnées et leurs horodatages. Le MP4 recommence à la fin.
                for packet in capture.iter_frames(loop_mp4=True):
                    # Utilise une horloge adaptée aux durées, indépendante des corrections de l’heure
                    # système.
                    now = time.monotonic()
                    # Relit les contours toutes les cinq secondes environ pour prendre en compte les
                    # modifications.
                    if now - last_spots_refresh >= 5.0:
                        # Cherche d’abord dans le backend, avec le dossier de la vidéo comme solution de
                        # secours.
                        fetched = fetch_spots(
                            http_client,
                            cfg.backend_api_url,
                            fallback_dir=video_path.parent,
                            username=cfg.admin_username,
                            password=cfg.admin_password,
                        )
                        # Garde les contours précédents si le chargement ne rapporte aucune place.
                        if fetched or not spots:
                            spots = fetched
                        # Enregistre le moment du chargement pour espacer les prochaines demandes.
                        last_spots_refresh = now

                    # Transforme l’image et les contours en une liste d’états de places.
                    preds = predictor.predict(packet.frame, spots)
                    # Publie au plus une fois toutes les deux secondes, même si les prédictions vont plus
                    # vite.
                    if (now - last_mqtt_publish) >= 2.0:
                        # Mémorise la cadence de ce lot avant d’envoyer les messages individuels.
                        last_mqtt_publish = now
                        # Chaque place reçoit son propre message MQTT.
                        for pred in preds:
                            # Associe l’état de la place au temps du clip, à l’heure de lecture et à
                            # cette exécution.
                            publisher.publish_observation(
                                spot_id=pred.spot_id,
                                state=pred.state,
                                observed_at=packet.observed_at,
                                session_id=session_id,
                                confidence=pred.confidence,
                                video_time_sec=packet.video_time_sec,
                            )

                    # Export one complete annotated pass when SAVE_ANNOTATED_VIDEO=true
                    # Sans export actif, la boucle continue simplement à analyser et à publier.
                    if video_writer is not None:
                        # Prend le temps du clip. Pour une source sans position vidéo, la valeur utilisée
                        # est zéro.
                        vtime = packet.video_time_sec or 0.0
                        # Si le temps recule, le MP4 est revenu au début après un tour.
                        if prev_video_time >= 0 and vtime < prev_video_time:
                            # Termine le fichier pour que le lecteur vidéo puisse l’ouvrir.
                            video_writer.close()
                            # Désactive l’export pour les tours suivants.
                            video_writer = None
                            logger.info("Finished writing annotated video: %s", cfg.annotated_video_path)
                        # Pendant le premier passage, ajoute les résultats visuels à chaque image
                        # exportée.
                        else:
                            # Indexe les états par identifiant de place pour les retrouver au moment du
                            # dessin.
                            states = {p.spot_id: p.state for p in preds}
                            # Récupère les boîtes des véhicules quand le prédicteur en fournit.
                            detections = getattr(predictor, "last_detections", None)
                            # Dessine les boîtes et les états sur une copie de l’image.
                            annotated = annotator.annotate(packet.frame, spots, states, detections)
                            # Ajoute l’image annotée au fichier de sortie.
                            video_writer.write(annotated)
                            # Garde cette position pour détecter un retour en arrière à l’image suivante.
                            prev_video_time = vtime

                    # Ralentit la boucle pour éviter une analyse en continu sans pause.
                    time.sleep(0.25)
            # Ces erreurs interrompent la capture en cours et permettent au service de se relancer.
            except (httpx.HTTPError, MQTTException, OSError, RuntimeError, ValueError) as exc:
                logger.warning("Capture loop interrupted (%s), retrying in 3s...", exc)
                # Attend trois secondes avant de retenter la capture.
                time.sleep(3.0)
    # Libère les ressources à la sortie, y compris lors d’une interruption.
    finally:
        # Un export encore ouvert doit être terminé avant la fermeture.
        if video_writer is not None:
            video_writer.close()
        # Arrête la connexion MQTT.
        publisher.close()
        # Ferme le client qui interroge le backend.
        http_client.close()


# Lance la boucle quand le module est exécuté directement.
if __name__ == "__main__":
    run_service()
