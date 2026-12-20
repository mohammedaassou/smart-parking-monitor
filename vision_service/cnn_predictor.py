"""Spot-crop ParkingCNN classifier implementing the shared SpotPredictor contract."""
from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from vision_service.predictors import (
    SpotPrediction,
    SpotZone,
    VehicleDetection,
    crop_spot_bgr,
)


def build_parking_cnn():
    """Build the compact 2-class (`empty` vs `not_empty`) CNN shared by training and inference."""
    from torch import nn

    return nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(64, 2),
    )


def preprocess_crop_rgb(crop_bgr: np.ndarray, img_size: int) -> np.ndarray:
    """Convert a BGR spot crop to a resized CHW float32 array in `[0, 1]`."""
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    return np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))


class CNNPredictor:
    """Classifies cropped spot patches directly (`empty` vs `not_empty`) behind SpotPredictor."""

    def __init__(self, model_path: str, occ_threshold: float = 0.5) -> None:
        """Load trained ParkingCNN checkpoint weights once for fast batched inference."""
        import torch

        self.model_path = model_path
        self.occ_threshold = occ_threshold
        self.last_detections: list[VehicleDetection] = []
        self.device = torch.device("cpu")

        ckpt = torch.load(model_path, map_location=self.device, weights_only=True)
        self.img_size = int(ckpt.get("img_size", 64))
        class_to_idx = ckpt.get("class_to_idx", {"empty": 0, "not_empty": 1})
        self.occupied_idx = int(class_to_idx.get("not_empty", 1))

        self.model = build_parking_cnn().to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    def predict(self, frame: np.ndarray, spots: list[SpotZone]) -> list[SpotPrediction]:
        """Crop every configured spot polygon from `frame` and run one batched CNN pass."""
        import torch

        if not spots:
            return []

        batch_arrays: list[np.ndarray] = []
        valid_indices: list[int] = []
        for idx, spot in enumerate(spots):
            crop = crop_spot_bgr(frame, spot.polygon)
            if crop is None:
                continue
            batch_arrays.append(preprocess_crop_rgb(crop, self.img_size))
            valid_indices.append(idx)

        probs_by_idx: dict[int, float] = {}
        if batch_arrays:
            tensor = torch.from_numpy(np.stack(batch_arrays)).to(self.device)
            with torch.no_grad():
                logits = self.model(tensor)
                probs = torch.softmax(logits, dim=1)[:, self.occupied_idx].tolist()
            probs_by_idx = dict(zip(valid_indices, probs))

        predictions: list[SpotPrediction] = []
        for idx, spot in enumerate(spots):
            prob_occ = float(probs_by_idx.get(idx, 0.0))
            state: Literal["occupied", "vacant"] = (
                "occupied" if prob_occ >= self.occ_threshold else "vacant"
            )
            conf = prob_occ if state == "occupied" else 1.0 - prob_occ
            predictions.append(
                SpotPrediction(
                    spot_id=spot.spot_id,
                    state=state,
                    confidence=round(conf, 4),
                    overlap_score=round(prob_occ, 4),
                )
            )
        return predictions
