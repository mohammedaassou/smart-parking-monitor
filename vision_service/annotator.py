from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np

from vision_service.predictors import SpotZone, VehicleDetection
from vision_service.spot_helpers import summarize_occupancy

# BGR colors for OpenCV drawing
STATE_COLORS: dict[str, tuple[int, int, int]] = {
    "vacant": (94, 197, 34),     # Green
    "occupied": (68, 68, 239),   # Red
    "unknown": (175, 163, 156),  # Gray
}


class FrameAnnotator:
    """Draws spot polygons, states, vehicle boxes, and summary banner for MP4 export (R3, R9)."""

    # Draw vehicles, spot states, and totals on a copy of the original frame.
    def annotate(
        self,
        frame: np.ndarray,
        spots: list[SpotZone],
        states: Mapping[str, str],
        vehicles: list[VehicleDetection] | None = None,
    ) -> np.ndarray:
        # Le dessin se fait sur une copie pour que le modèle conserve l’image d’origine.
        canvas = frame.copy()

        # Ajoute les boîtes de véhicules seulement quand elles sont disponibles.
        if vehicles:
            for veh in vehicles:
                # Les véhicules aériens peuvent fournir les quatre sommets d’une boîte inclinée.
                if veh.polygon:
                    # Convertit les sommets en entiers dans le format attendu par OpenCV.
                    vpts = np.array(veh.polygon, dtype=np.int32).reshape((-1, 1, 2))
                    # Dessine le contour fermé de la boîte inclinée.
                    cv2.polylines(canvas, [vpts], isClosed=True, color=(245, 158, 11), thickness=1)
                # Pour la caméra CCTV, deux coins suffisent à dessiner le rectangle.
                else:
                    x1, y1, x2, y2 = (int(v) for v in veh.bbox)
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), (245, 158, 11), 1)

        # Dessine ensuite les contours et les identifiants des places.
        for spot in spots:
            # Une place sans prédiction est dessinée avec l’état inconnu.
            state = states.get(spot.spot_id, "unknown")
            # Utilise le gris pour un état absent de la palette.
            color = STATE_COLORS.get(state, STATE_COLORS["unknown"])
            # Prépare les sommets du contour au format utilisé par OpenCV.
            pts = np.array(spot.polygon, dtype=np.int32).reshape((-1, 1, 2))
            # Ferme la ligne pour relier le dernier sommet au premier.
            cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)

            # Place l’identifiant près du premier sommet du contour.
            label_x = int(pts[0][0][0])
            # Garde assez de marge pour que le texte reste visible en haut de l’image.
            label_y = max(18, int(pts[0][0][1]) - 6)
            # Écrit l’identifiant de la place en réutilisant la couleur de son état.
            cv2.putText(
                canvas,
                spot.spot_id,
                (label_x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

        # Récupère les compteurs et le taux calculés à partir de tous les états.
        total, occupied_count, vacant_count, unknown_count, rate = summarize_occupancy(spots, states)
        # Quand le taux est indisponible, affiche le nombre de places inconnues.
        if rate is None:
            banner = f"Occupied: {occupied_count} | Free: {vacant_count} | Unknown: {unknown_count} | Rate: N/A"
        # Si les états sont connus, affiche le taux avec le total de places.
        else:
            banner = f"Occupied: {occupied_count}/{total} | Free: {vacant_count} | Rate: {rate}%"

        # Crée un fond foncé pour rendre le bandeau lisible sur la vidéo.
        cv2.rectangle(canvas, (12, 12), (min(canvas.shape[1] - 12, 680), 50), (15, 23, 42), -1)
        # Dessine le texte du bandeau au-dessus des contours.
        cv2.putText(
            canvas,
            banner,
            (22, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        # Renvoie la copie annotée à l’aperçu ou au fichier de sortie.
        return canvas


class AnnotatedVideoWriter:
    """Lazy MP4 writer saving one clean annotated demo pass without unbounded growth."""

    # Remember the export path and frame rate until the first frame supplies the size.
    def __init__(self, out_path: str | Path, fps: float = 5.0) -> None:
        # Convertit le chemin pour pouvoir créer son dossier parent.
        self.out_path = Path(out_path)
        # Mémorise la cadence d’écriture du fichier en images par seconde.
        self.fps = fps
        # Le fichier s’ouvre à la première image, quand sa taille est connue.
        self._writer: cv2.VideoWriter | None = None

    # Open the MP4 on the first frame, then append each annotated frame.
    def write(self, frame: np.ndarray) -> None:
        # Le premier appel crée le dossier et prépare le fichier MP4.
        if self._writer is None:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            # OpenCV lit la taille comme hauteur puis largeur dans le tableau.
            h, w = frame.shape[:2]
            # Ouvre un fichier MP4 avec le codec mp4v, la cadence et la taille largeur–hauteur.
            self._writer = cv2.VideoWriter(
                str(self.out_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps,
                (w, h),
            )
        # Ajoute cette image annotée au fichier en cours.
        self._writer.write(frame)

    # Release the writer so OpenCV can finish the MP4 file.
    def close(self) -> None:
        # Un export peut se terminer sans qu’aucune image ait été écrite.
        if self._writer is not None:
            # La fermeture permet à OpenCV de finaliser le fichier MP4.
            self._writer.release()
            # Oublie l’objet d’écriture après sa fermeture.
            self._writer = None
