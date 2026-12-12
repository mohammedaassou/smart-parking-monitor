from dataclasses import dataclass
from pathlib import Path
from typing import Literal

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


def _to_valid_polygon(points: list[list[float]]) -> Polygon | None:
    if len(points) < 3:
        return None
    geom = Polygon(points)
    if not geom.is_valid:
        geom = geom.buffer(0)
    return geom if geom.area > 0 else None


def compute_overlap_score(
    spot_polygon: list[list[float]],
    vehicle_bbox: tuple[float, float, float, float],
    mode: Literal["iou", "spot_cover"] = "iou",
    vehicle_polygon: list[list[float]] | None = None,
) -> float:
    """Compute IoU (or spot coverage ratio) between a spot polygon and a vehicle box/polygon."""
    spot_geom = _to_valid_polygon(spot_polygon)
    if spot_geom is None:
        return 0.0

    veh_geom: Polygon | None = None
    if vehicle_polygon:
        veh_geom = _to_valid_polygon(vehicle_polygon)
    if veh_geom is None:
        vx1, vy1, vx2, vy2 = vehicle_bbox
        if vx2 <= vx1 or vy2 <= vy1:
            return 0.0
        veh_geom = box(vx1, vy1, vx2, vy2)

    inter_area = spot_geom.intersection(veh_geom).area
    if inter_area <= 0:
        return 0.0

    if mode == "spot_cover":
        return float(inter_area / spot_geom.area)

    union_area = spot_geom.union(veh_geom).area
    return float(inter_area / union_area) if union_area > 0 else 0.0


class ZoneIoUMatcher:
    """Matches YOLO vehicle detections against configured spot polygons (R2)."""

    def __init__(
        self,
        iou_threshold: float = 0.25,
        overlap_mode: Literal["iou", "spot_cover"] = "iou",
    ) -> None:
        self.iou_threshold = iou_threshold
        self.overlap_mode = overlap_mode

    def match(
        self,
        spots: list[SpotZone],
        detections: list[VehicleDetection],
    ) -> list[SpotPrediction]:
        predictions: list[SpotPrediction] = []
        for spot in spots:
            best_score = 0.0
            best_conf = 0.0
            for det in detections:
                score = compute_overlap_score(
                    spot.polygon,
                    det.bbox,
                    mode=self.overlap_mode,
                    vehicle_polygon=det.polygon,
                )
                if score > best_score:
                    best_score = score
                    best_conf = det.confidence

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


def resolve_weights_from_mlflow(
    tracking_uri: str,
    model_name: str,
    alias: str,
    fallback_path: str,
) -> str:
    """Download registered @champion weights from MLflow if available, else use fallback."""
    try:
        import mlflow
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri)
        mv = client.get_model_version_by_alias(model_name, alias)
        local_dir = mlflow.artifacts.download_artifacts(artifact_uri=mv.source)
        pt_files = list(Path(local_dir).rglob("*.pt"))
        if pt_files:
            return str(pt_files[0])
    except Exception:
        pass
    return fallback_path


class YOLODetector:
    """Runs YOLO (standard boxes or oriented aerial OBB) and filters vehicle classes (R2, R15)."""

    def __init__(
        self,
        model_path: str = "yolov8n-obb.pt",
        conf_threshold: float = 0.20,
        imgsz: int = 1280,
        mlflow_tracking_uri: str | None = None,
        mlflow_model_name: str | None = None,
        mlflow_model_alias: str = "champion",
    ) -> None:
        from ultralytics import YOLO

        resolved_path = model_path
        if mlflow_tracking_uri and mlflow_model_name:
            resolved_path = resolve_weights_from_mlflow(
                mlflow_tracking_uri, mlflow_model_name, mlflow_model_alias, model_path
            )

        self.model_path = resolved_path
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.model = YOLO(resolved_path)

    def detect_vehicles(self, frame: np.ndarray) -> list[VehicleDetection]:
        results = self.model(frame, imgsz=self.imgsz, conf=self.conf_threshold, verbose=False)
        if not results:
            return []

        res = results[0]
        names = getattr(res, "names", None) or getattr(self.model, "names", {})
        vehicles: list[VehicleDetection] = []

        # Oriented Bounding Boxes (e.g., yolov8n-obb.pt for overhead/aerial views)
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
