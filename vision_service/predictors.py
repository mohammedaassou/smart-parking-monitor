"""Unified SpotPredictor contract, YOLOv8 + IoU predictor, and spot crop helper (R2, R15)."""
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from shapely import STRtree
from shapely.geometry import Polygon, box

# Supported vehicle class names across COCO (angled CCTV) and DOTAv1 OBB (aerial top-down)
VEHICLE_CLASS_NAMES: set[str] = {
    "car",
    "motorcycle",
    "bus",
    "truck",
    "small vehicle",
    "large vehicle",
}


# Une place est définie dans les coordonnées en pixels de cette caméra.
@dataclass(frozen=True, slots=True)
class SpotZone:
    # Identifiant stable utilisé aussi dans les observations du backend.
    spot_id: str
    # Sommets du contour, sous forme de couples [x, y].
    polygon: list[list[float]]


# Format commun pour les véhicules détectés par les différents modèles YOLO.
@dataclass(frozen=True, slots=True)
class VehicleDetection:
    # Rectangle englobant donné par les coins supérieur gauche et inférieur droit.
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    # Score attribué par YOLO à cette détection.
    confidence: float
    # Identifiant numérique de la classe et son nom lisible, par exemple car.
    class_id: int
    class_name: str
    # Sommets de la boîte inclinée, quand le modèle aérien les fournit.
    polygon: list[list[float]] | None = None


# Résultat d’occupation produit pour une place.
@dataclass(frozen=True, slots=True)
class SpotPrediction:
    spot_id: str
    state: Literal["occupied", "vacant"]
    # Score associé à l’état retenu et score de chevauchement associé à la comparaison.
    confidence: float
    overlap_score: float


# Définit la méthode que le service peut appeler quel que soit le prédicteur.
class SpotPredictor(Protocol):
    """Prediction contract implemented by `YOLOPredictor` (`YOLO + IoU`)."""

    # Turn one frame and spot polygons into per-spot occupancy predictions.
    def predict(self, frame: np.ndarray, spots: list[SpotZone]) -> list[SpotPrediction]: ...


# Build a usable polygon from points, or return None if it has no area.
def _to_valid_polygon(points: list[list[float]]) -> Polygon | None:
    # Il faut au moins trois points pour définir une surface.
    if len(points) < 3:
        return None
    # Shapely convertit les points en une forme sur laquelle on peut calculer des surfaces.
    geom = Polygon(points)
    # Tente de réparer un contour qui se croise avant de mesurer sa surface.
    if not geom.is_valid:
        geom = geom.buffer(0)
    # Écarte une forme sans surface, même après réparation.
    return geom if geom.area > 0 else None


def _to_vehicle_polygon(
    vehicle_bbox: tuple[float, float, float, float],
    vehicle_polygon: list[list[float]] | None = None,
) -> Polygon | None:
    """Build vehicle geometry once so both single-pair and batch matchers share identical shapes."""
    # Préfère les sommets de la boîte inclinée quand ils définissent une surface valide.
    veh_geom = _to_valid_polygon(vehicle_polygon) if vehicle_polygon else None
    if veh_geom is not None:
        return veh_geom
    # Sinon, reprend les deux coins du rectangle classique.
    vx1, vy1, vx2, vy2 = vehicle_bbox
    # Un rectangle de largeur ou de hauteur nulle est ignoré.
    return box(vx1, vy1, vx2, vy2) if (vx2 > vx1 and vy2 > vy1) else None


# Measure the shared area against the union or against the spot alone.
def compute_overlap_score(
    spot_polygon: list[list[float]],
    vehicle_bbox: tuple[float, float, float, float],
    mode: Literal["iou", "spot_cover"] = "iou",
    vehicle_polygon: list[list[float]] | None = None,
) -> float:
    """Compute IoU (or spot coverage ratio) between a spot polygon and a vehicle box/polygon."""
    # Construit les deux formes que l’on veut comparer.
    spot_geom = _to_valid_polygon(spot_polygon)
    veh_geom = _to_vehicle_polygon(vehicle_bbox, vehicle_polygon) if spot_geom is not None else None
    # Sans deux surfaces utilisables, le chevauchement vaut zéro.
    if spot_geom is None or veh_geom is None:
        return 0.0

    # L’intersection est la surface commune aux deux formes.
    inter_area = spot_geom.intersection(veh_geom).area
    # Deux formes qui se touchent sur un bord n’ont pas de surface commune.
    if inter_area <= 0:
        return 0.0

    # spot_cover divise la surface commune par la surface de la place.
    if mode == "spot_cover":
        return float(inter_area / spot_geom.area)

    # L’union compte la surface totale des deux formes, une seule fois là où elles se recouvrent.
    union_area = spot_geom.union(veh_geom).area
    # En mode IoU, divise la surface commune par l’union.
    return float(inter_area / union_area) if union_area > 0 else 0.0


class ZoneIoUMatcher:
    """Matches detected vehicle boxes against configured spot polygons (R2)."""

    # Set the overlap rule and the minimum score that marks a spot occupied.
    def __init__(
        self,
        iou_threshold: float = 0.25,
        overlap_mode: Literal["iou", "spot_cover"] = "iou",
    ) -> None:
        # Ce seuil s’applique au score, quelle que soit la formule choisie.
        self.iou_threshold = iou_threshold
        # Mémorise la formule à utiliser pour toutes les places de ce prédicteur.
        self.overlap_mode = overlap_mode

    # Prebuild geometries once and query a Shapely STRtree for intersecting vehicles.
    def match(
        self,
        spots: list[SpotZone],
        detections: list[VehicleDetection],
    ) -> list[SpotPrediction]:
        # Stocke les formes et leurs scores dans le même ordre pour les retrouver par index.
        veh_geoms: list[Polygon] = []
        veh_confs: list[float] = []
        # Chaque forme de véhicule est calculée une fois pour cette image.
        for det in detections:
            veh_geom = _to_vehicle_polygon(det.bbox, det.polygon)
            # Ignore les boîtes sans surface exploitable.
            if veh_geom is not None:
                veh_geoms.append(veh_geom)
                veh_confs.append(det.confidence)

        # L’index spatial permet de chercher seulement les véhicules proches de chaque place.
        tree = STRtree(veh_geoms) if veh_geoms else None
        # La méthode renverra un résultat par place configurée.
        predictions: list[SpotPrediction] = []
        # Pour chaque place, cherche le véhicule qui la recouvre le mieux.
        for spot in spots:
            # Sans chevauchement, le meilleur score et sa confiance commencent à zéro.
            best_score = 0.0
            best_conf = 0.0
            # Ne construit le contour de la place que s’il y a des véhicules à comparer.
            spot_geom = _to_valid_polygon(spot.polygon) if tree is not None else None
            # Le calcul nécessite une place valide et un index de véhicules disponible.
            if spot_geom is not None and tree is not None:
                # La surface de la place est réutilisée pour tous les véhicules candidats.
                spot_area = spot_geom.area
                # Demande à l’index les indices des véhicules qui intersectent cette place.
                for idx in tree.query(spot_geom, predicate="intersects"):
                    # Récupère la forme et mesure sa surface commune avec la place.
                    veh_geom = veh_geoms[idx]
                    inter_area = spot_geom.intersection(veh_geom).area
                    # Ignore un simple contact entre deux bords.
                    if inter_area <= 0:
                        continue
                    # En mode spot_cover, compare la surface commune à la surface de la place.
                    if self.overlap_mode == "spot_cover":
                        score = float(inter_area / spot_area)
                    # En mode IoU, compare la surface commune à la surface totale des deux formes.
                    else:
                        union_area = spot_geom.union(veh_geom).area
                        score = float(inter_area / union_area) if union_area > 0 else 0.0
                    # Garde le meilleur chevauchement et la confiance donnée par YOLO à ce véhicule.
                    if score > best_score:
                        best_score = score
                        best_conf = veh_confs[idx]

            # La place est occupée si le meilleur score atteint le seuil configuré.
            state: Literal["occupied", "vacant"] = (
                "occupied" if best_score >= self.iou_threshold else "vacant"
            )
            # Assemble l’état de la place avec les scores arrondis.
            predictions.append(
                SpotPrediction(
                    spot_id=spot.spot_id,
                    state=state,
                    # Pour une place occupée, garde la confiance du véhicule. Pour une place libre,
                    # utilise un moins le meilleur chevauchement.
                    confidence=round(best_conf if state == "occupied" else 1.0 - best_score, 4),
                    overlap_score=round(best_score, 4),
                )
            )
        # Renvoie les états dans le même ordre que les places reçues.
        return predictions


class YOLOPredictor:
    """Runs YOLOv8 (standard boxes or aerial OBB) + ZoneIoUMatcher behind SpotPredictor."""

    # Load the YOLO weights and set up the matching rule for this camera.
    def __init__(
        self,
        model_path: str = "yolov8n-obb.pt",
        conf_threshold: float = 0.20,
        iou_threshold: float = 0.25,
        overlap_mode: Literal["iou", "spot_cover"] = "iou",
        imgsz: int = 1280,
    ) -> None:
        # Retarde l’import d’Ultralytics jusqu’au moment de créer un détecteur.
        from ultralytics import YOLO

        # Conserve le chemin et les réglages que la détection réutilisera.
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        # Charge le fichier de poids une fois pour tout le cycle de vie du prédicteur.
        self.model = YOLO(model_path)
        # Prépare la règle qui transforme des boîtes en états de places.
        self.matcher = ZoneIoUMatcher(iou_threshold=iou_threshold, overlap_mode=overlap_mode)
        # Avant la première image, aucune boîte n’est disponible pour le dessin.
        self.last_detections: list[VehicleDetection] = []

    # Run YOLO and keep vehicle results with their boxes, labels, and scores.
    def detect_vehicles(self, frame: np.ndarray) -> list[VehicleDetection]:
        # Analyse une image avec le seuil de confiance et la taille configurés.
        results = self.model(frame, imgsz=self.imgsz, conf=self.conf_threshold, verbose=False)
        # Une liste de résultats vide n’apporte aucune détection exploitable.
        if not results:
            return []

        # L’indice zéro désigne le résultat de l’unique image envoyée.
        res = results[0]
        # Cherche la correspondance numéro–nom de classe dans le résultat, puis dans le modèle.
        names = getattr(res, "names", None) or getattr(self.model, "names", {})
        # Les véhicules retenus seront ajoutés à cette liste.
        vehicles: list[VehicleDetection] = []

        # Oriented Bounding Boxes (e.g., yolov8n-obb.pt for aerial views)
        # Le modèle aérien peut renvoyer des rectangles orientés dans obb.
        obb = getattr(res, "obb", None)
        # Utilise cette branche uniquement si des boîtes inclinées sont disponibles.
        if obb is not None and len(obb) > 0:
            # Lit les quatre coins, le rectangle englobant, les scores et les classes.
            polys = obb.xyxyxyxy.tolist()
            bboxes = obb.xyxy.tolist()
            confs = obb.conf.tolist()
            classes = obb.cls.tolist()
            # zip associe les informations qui appartiennent à la même boîte.
            for poly, bbox, conf, cls_raw in zip(polys, bboxes, confs, classes):
                # Convertit l’identifiant numérique en entier avant la recherche du nom de classe.
                cls_id = int(cls_raw)
                # Normalise le nom pour le comparer à la liste de véhicules acceptés.
                cls_name = str(names.get(cls_id, "")).lower()
                # Ignore les objets que le projet ne traite pas comme véhicules.
                if cls_name not in VEHICLE_CLASS_NAMES:
                    continue
                # Convertit les deux coins de la boîte englobante en nombres Python.
                x1, y1, x2, y2 = (float(v) for v in bbox)
                # Conserve à la fois le rectangle englobant et les quatre sommets inclinés.
                vehicles.append(
                    VehicleDetection(
                        bbox=(x1, y1, x2, y2),
                        confidence=float(conf),
                        class_id=cls_id,
                        class_name=cls_name,
                        polygon=[[float(p[0]), float(p[1])] for p in poly],
                    )
                )
            # Le résultat aérien est complet. Il peut être comparé aux places.
            return vehicles

        # Standard axis-aligned bounding boxes (e.g., yolov8n.pt for angled CCTV)
        # Pour le modèle CCTV standard, lit les boîtes rectangulaires de l’image.
        boxes = getattr(res, "boxes", None)
        # Si le résultat ne fournit pas de boîtes, la liste reste vide.
        if boxes is None:
            return vehicles

        # Traite chaque boîte indépendamment.
        for box_item in boxes:
            # Lit la classe de cette boîte, puis traduit son numéro en nom lisible.
            cls_id = int(box_item.cls[0])
            cls_name = str(names.get(cls_id, "")).lower()
            # Une personne peut être détectée par YOLO mais ne rentre pas dans cette liste de véhicules.
            if cls_name not in VEHICLE_CLASS_NAMES:
                continue
            # Lit le score de confiance associé à la boîte en cours.
            conf = float(box_item.conf[0])
            # Convertit x1, y1, x2 et y2 en coordonnées en pixels utilisables par le reste du code.
            x1, y1, x2, y2 = (float(v) for v in box_item.xyxy[0].tolist())
            # Crée un objet VehicleDetection qu’on pourra utiliser pour le dessin et le chevauchement.
            vehicles.append(
                VehicleDetection(
                    bbox=(x1, y1, x2, y2),
                    confidence=conf,
                    class_id=cls_id,
                    class_name=cls_name,
                )
            )
        # Renvoie uniquement les objets retenus comme véhicules.
        return vehicles

    # Match detected vehicles to spots and keep their boxes for drawing.
    def predict(self, frame: np.ndarray, spots: list[SpotZone]) -> list[SpotPrediction]:
        # Garde les boîtes les plus récentes pour que l’annotateur puisse les dessiner.
        self.last_detections = self.detect_vehicles(frame)
        # Transforme les détections de véhicules en décisions pour les places configurées.
        return self.matcher.match(spots, self.last_detections)


def crop_spot_bgr(frame: np.ndarray, polygon: list[list[float]]) -> np.ndarray | None:
    """Crop a clamped BGR bounding rectangle around one spot polygon, or None if empty."""
    # Un contour vide ne permet pas de découper une image.
    if not polygon:
        return None
    # Un tableau d’image est indexé par hauteur puis par largeur.
    height, width = frame.shape[:2]
    # Sépare les coordonnées horizontales et verticales des sommets.
    xs, ys = zip(*polygon)
    # Calcule le rectangle englobant du contour et le limite aux bords de l’image.
    x1, x2 = max(0, round(min(xs))), min(width, round(max(xs)))
    y1, y2 = max(0, round(min(ys))), min(height, round(max(ys)))
    # Si ce rectangle est vide après découpage, renonce à la vignette.
    if x1 >= x2 or y1 >= y2:
        return None
    # Sélectionne d’abord les lignes y, puis les colonnes x.
    return frame[y1:y2, x1:x2]
