"""Unified SpotPredictor contract, YOLOv8 + IoU predictor, and spot crop helper (R2, R15)."""
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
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


@dataclass(frozen=True, slots=True)
class SpotZone:
    spot_id: str
    polygon: list[list[float]]


@dataclass(frozen=True, slots=True)
class VehicleDetection:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str
    polygon: list[list[float]] | None = None


@dataclass(frozen=True, slots=True)
class SpotPrediction:
    spot_id: str
    state: Literal["occupied", "vacant"]
    confidence: float
    overlap_score: float


class SpotPredictor(Protocol):
    """Prediction contract implemented by `YOLOPredictor` (`YOLO + IoU`)."""

    # Turn one frame and spot polygons into per-spot occupancy predictions.
    def predict(self, frame: np.ndarray, spots: list[SpotZone]) -> list[SpotPrediction]: ...


# Build a usable polygon from points, or return None if it has no area.
def _to_valid_polygon(points: list[list[float]]) -> Polygon | None:
    if len(points) < 3:
        return None
    geom = Polygon(points)
    if not geom.is_valid:
        geom = geom.buffer(0)
    return geom if geom.area > 0 else None


def _to_vehicle_polygon(
    vehicle_bbox: tuple[float, float, float, float],
    vehicle_polygon: list[list[float]] | None = None,
) -> Polygon | None:
    """Build vehicle geometry once so both single-pair and batch matchers share identical shapes."""
    veh_geom = _to_valid_polygon(vehicle_polygon) if vehicle_polygon else None
    if veh_geom is not None:
        return veh_geom
    vx1, vy1, vx2, vy2 = vehicle_bbox
    return box(vx1, vy1, vx2, vy2) if (vx2 > vx1 and vy2 > vy1) else None


# Measure the shared area against the union or against the spot alone.
def compute_overlap_score(
    spot_polygon: list[list[float]],
    vehicle_bbox: tuple[float, float, float, float],
    mode: Literal["iou", "spot_cover"] = "iou",
    vehicle_polygon: list[list[float]] | None = None,
) -> float:
    """Compute IoU (or spot coverage ratio) between a spot polygon and a vehicle box/polygon."""
    spot_geom = _to_valid_polygon(spot_polygon)
    veh_geom = _to_vehicle_polygon(vehicle_bbox, vehicle_polygon) if spot_geom is not None else None
    if spot_geom is None or veh_geom is None:
        return 0.0

    inter_area = spot_geom.intersection(veh_geom).area
    if inter_area <= 0:
        return 0.0

    if mode == "spot_cover":
        return float(inter_area / spot_geom.area)

    union_area = spot_geom.union(veh_geom).area
    return float(inter_area / union_area) if union_area > 0 else 0.0


class ZoneIoUMatcher:
    """Matches detected vehicle boxes against configured spot polygons (R2)."""

    # Set the overlap rule and the minimum score that marks a spot occupied.
    def __init__(
        self,
        iou_threshold: float = 0.25,
        overlap_mode: Literal["iou", "spot_cover"] = "iou",
    ) -> None:
        self.iou_threshold = iou_threshold
        self.overlap_mode = overlap_mode

    # Prebuild geometries once and reject non-overlapping bounding boxes before Shapely intersection.
    def match(
        self,
        spots: list[SpotZone],
        detections: list[VehicleDetection],
    ) -> list[SpotPrediction]:
        prepared_dets: list[tuple[Polygon, tuple[float, float, float, float], float]] = []
        for det in detections:
            veh_geom = _to_vehicle_polygon(det.bbox, det.polygon)
            if veh_geom is not None:
                prepared_dets.append((veh_geom, veh_geom.bounds, det.confidence))

        predictions: list[SpotPrediction] = []
        for spot in spots:
            best_score = 0.0
            best_conf = 0.0
            spot_geom = _to_valid_polygon(spot.polygon) if prepared_dets else None
            if spot_geom is not None:
                sx1, sy1, sx2, sy2 = spot_geom.bounds
                spot_area = spot_geom.area
                for veh_geom, (vx1, vy1, vx2, vy2), det_conf in prepared_dets:
                    # Fast AABB guard avoids >99% of Shapely polygon intersections on large lots.
                    if sx2 <= vx1 or vx2 <= sx1 or sy2 <= vy1 or vy2 <= sy1:
                        continue
                    inter_area = spot_geom.intersection(veh_geom).area
                    if inter_area <= 0:
                        continue
                    if self.overlap_mode == "spot_cover":
                        score = float(inter_area / spot_area)
                    else:
                        union_area = spot_geom.union(veh_geom).area
                        score = float(inter_area / union_area) if union_area > 0 else 0.0
                    if score > best_score:
                        best_score = score
                        best_conf = det_conf

            state: Literal["occupied", "vacant"] = (
                "occupied" if best_score >= self.iou_threshold else "vacant"
            )
            predictions.append(
                SpotPrediction(
                    spot_id=spot.spot_id,
                    state=state,
                    confidence=round(best_conf if state == "occupied" else 1.0 - best_score, 4),
                    overlap_score=round(best_score, 4),
                )
            )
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
        from ultralytics import YOLO

        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.model = YOLO(model_path)
        self.matcher = ZoneIoUMatcher(iou_threshold=iou_threshold, overlap_mode=overlap_mode)
        self.last_detections: list[VehicleDetection] = []

    # Run YOLO and keep vehicle results with their boxes, labels, and scores.
    def detect_vehicles(self, frame: np.ndarray) -> list[VehicleDetection]:
        results = self.model(frame, imgsz=self.imgsz, conf=self.conf_threshold, verbose=False)
        if not results:
            return []

        res = results[0]
        names = getattr(res, "names", None) or getattr(self.model, "names", {})
        vehicles: list[VehicleDetection] = []

        # Oriented Bounding Boxes (e.g., yolov8n-obb.pt for aerial views)
        obb = getattr(res, "obb", None)
        if obb is not None and len(obb) > 0:
            polys = obb.xyxyxyxy.tolist()
            bboxes = obb.xyxy.tolist()
            confs = obb.conf.tolist()
            classes = obb.cls.tolist()
            for poly, bbox, conf, cls_raw in zip(polys, bboxes, confs, classes):
                cls_id = int(cls_raw)
                cls_name = str(names.get(cls_id, "")).lower()
                if cls_name not in VEHICLE_CLASS_NAMES:
                    continue
                x1, y1, x2, y2 = (float(v) for v in bbox)
                vehicles.append(
                    VehicleDetection(
                        bbox=(x1, y1, x2, y2),
                        confidence=float(conf),
                        class_id=cls_id,
                        class_name=cls_name,
                        polygon=[[float(p[0]), float(p[1])] for p in poly],
                    )
                )
            return vehicles

        # Standard axis-aligned bounding boxes (e.g., yolov8n.pt for angled CCTV)
        boxes = getattr(res, "boxes", None)
        if boxes is None:
            return vehicles

        for box_item in boxes:
            cls_id = int(box_item.cls[0])
            cls_name = str(names.get(cls_id, "")).lower()
            if cls_name not in VEHICLE_CLASS_NAMES:
                continue
            conf = float(box_item.conf[0])
            x1, y1, x2, y2 = (float(v) for v in box_item.xyxy[0].tolist())
            vehicles.append(
                VehicleDetection(
                    bbox=(x1, y1, x2, y2),
                    confidence=conf,
                    class_id=cls_id,
                    class_name=cls_name,
                )
            )
        return vehicles

    # Match detected vehicles to spots and keep their boxes for drawing.
    def predict(self, frame: np.ndarray, spots: list[SpotZone]) -> list[SpotPrediction]:
        self.last_detections = self.detect_vehicles(frame)
        return self.matcher.match(spots, self.last_detections)


def crop_spot_bgr(frame: np.ndarray, polygon: list[list[float]]) -> np.ndarray | None:
    """Crop a clamped BGR bounding rectangle around one spot polygon, or None if empty."""
    if not polygon:
        return None
    height, width = frame.shape[:2]
    xs, ys = zip(*polygon)
    x1, x2 = max(0, round(min(xs))), min(width, round(max(xs)))
    y1, y2 = max(0, round(min(ys))), min(height, round(max(ys)))
    if x1 >= x2 or y1 >= y2:
        return None
    return frame[y1:y2, x1:x2]
