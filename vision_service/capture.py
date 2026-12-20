import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone

import cv2
import numpy as np


# Regroupe l’image et les informations de lecture dans un seul objet transmis au service.
@dataclass(slots=True)
class FramePacket:
    """Single video frame with capture timestamps (R2, R6)."""

    # Tableau NumPy qui contient les pixels de l’image.
    frame: np.ndarray
    # Numéro de l’image dans la vidéo, utile pour choisir lesquelles analyser.
    frame_index: int
    # Position dans le MP4, en secondes. Elle reste vide pour un flux en direct.
    video_time_sec: float | None
    # Heure UTC à laquelle cette image a été lue par le service.
    observed_at: datetime


class StreamCapture:
    """Reads frames from recorded MP4 (V1) or live RTSP/HTTP stream (V2)."""

    # Store the source and clamp the interval to at least one frame.
    def __init__(self, source_uri: str, source_type: str = "mp4", frame_step: int = 15) -> None:
        # Garde la source et son type pour ouvrir la vidéo au moment de l’itération.
        self.source_uri = source_uri
        self.source_type = source_type
        # Évite un pas nul dans le calcul du reste de la division.
        self.frame_step = max(1, frame_step)
        # Avant la première lecture, aucune image n’a d’instant de lecture.
        self.last_frame_at: float | None = None

    # Yield every Nth frame with its video position and the UTC time it was read.
    def iter_frames(self, loop_mp4: bool = False) -> Iterator[FramePacket]:
        # Demande à OpenCV de lire le fichier ou le flux configuré.
        cap = cv2.VideoCapture(self.source_uri)
        # Signale une source inaccessible avant d’entrer dans la boucle.
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video source: {self.source_uri}")

        # Utilise 25 images par seconde si la source ne renseigne pas sa cadence.
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        # La numérotation du clip commence à zéro.
        frame_index = 0
        # La capture doit être libérée même si la lecture est interrompue.
        try:
            while True:
                # OpenCV renvoie un indicateur de réussite et les pixels de l’image.
                ok, frame = cap.read()
                # Une lecture peut échouer à la fin du fichier ou si la source est interrompue.
                if not ok:
                    # Pour un MP4 en boucle, tente de replacer le lecteur au début du fichier.
                    if loop_mp4 and self.source_type == "mp4":
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        # Le premier numéro redevient zéro après le retour au début.
                        frame_index = 0
                        # Passe à la tentative de lecture suivante.
                        continue
                    # Sans lecture en boucle, quitte quand plus aucune image n’est disponible.
                    break

                # Note la dernière lecture avec une horloge adaptée à la mesure des durées.
                self.last_frame_at = time.monotonic()
                # Envoie les images 0, 15, 30, etc. si le pas est de 15.
                if frame_index % self.frame_step == 0:
                    # Demande à OpenCV la position dans le clip, exprimée en millisecondes.
                    pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                    # Convertit cette position en secondes, ou l’estime à partir du numéro d’image.
                    video_time_sec = (
                        float(pos_msec) / 1000.0
                        if pos_msec and pos_msec > 0
                        else frame_index / float(fps)
                    )
                    # yield transmet une image au service et reprend ici quand il demande la suivante.
                    yield FramePacket(
                        frame=frame,
                        frame_index=frame_index,
                        # Pour un MP4, conserve la position à la milliseconde près.
                        video_time_sec=round(video_time_sec, 3) if self.source_type == "mp4" else None,
                        # Mesure séparément l’heure réelle de la lecture en UTC.
                        observed_at=datetime.now(timezone.utc),
                    )
                # Compte aussi les images décodées qui ne sont pas envoyées au modèle.
                frame_index += 1
        # Libère le lecteur, que la boucle se termine normalement ou sur une erreur.
        finally:
            cap.release()
