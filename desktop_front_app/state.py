"""Shared application state and pure spot/image helpers for desktop_front_app."""
from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from vision_service.predictors import SpotZone, VehicleDetection

SectionName = Literal["draw", "live"]


def summarize_states(spots: list[SpotZone], states: dict[str, str]) -> tuple[int, int, str]:
    """Compute `(occupied, vacant, rate_label)` without counting unknown spots as vacant (R9)."""
    occ = sum(1 for s in spots if states.get(s.spot_id) == "occupied")
    vac = sum(1 for s in spots if states.get(s.spot_id) == "vacant")
    total = len(spots)
    if total == 0:
        return 0, 0, "No spots"
    if (occ + vac) < total:
        return occ, vac, "Pending"
    return occ, vac, f"{round(100.0 * occ / total, 1)}%"


def bgr_to_pil_image(frame_bgr: np.ndarray, target_size: tuple[int, int] | None = None) -> Image.Image:
    """Convert an OpenCV BGR frame directly to PIL RGB so CustomTkinter renders without JPEG overhead."""
    resized = (
        cv2.resize(frame_bgr, target_size, interpolation=cv2.INTER_LINEAR)
        if target_size is not None
        else frame_bgr
    )
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def fit_frame_size(frame_w: int, frame_h: int, max_w: int, max_h: int) -> tuple[int, int]:
    """Fit a video frame inside container bounds while preserving its exact aspect ratio."""
    if frame_w <= 0 or frame_h <= 0:
        raise ValueError("Frame dimensions must be positive")
    scale = min(max(1, max_w) / float(frame_w), max(1, max_h) / float(frame_h))
    return max(1, int(frame_w * scale)), max(1, int(frame_h * scale))


def spots_to_zones(spots: list[dict]) -> list[SpotZone]:
    """Convert raw `{spot_id, polygon}` dicts into `SpotZone` objects."""
    return [SpotZone(spot_id=s["spot_id"], polygon=s["polygon"]) for s in spots]


def next_spot_id(spots: list[dict]) -> str:
    """Return the next unused `P-XX` identifier so spot IDs never collide (R1)."""
    used = {s["spot_id"] for s in spots}
    idx = len(spots) + 1
    while f"P-{idx:02d}" in used:
        idx += 1
    return f"P-{idx:02d}"


def append_spot_rect(
    spots: list[dict],
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    min_size: int = 10,
) -> dict | None:
    """Append a normalized rectangle spot if large enough so tiny accidental clicks are ignored."""
    left, right = min(int(x1), int(x2)), max(int(x1), int(x2))
    top, bottom = min(int(y1), int(y2)), max(int(y1), int(y2))
    if (right - left) < min_size or (bottom - top) < min_size:
        return None
    item = {
        "spot_id": next_spot_id(spots),
        "polygon": [[left, top], [right, top], [right, bottom], [left, bottom]],
    }
    spots.append(item)
    return item


@dataclass
class AppState:
    """Thread-safe container shared between Draw Spots and Live Occupancy sections."""

    video_path: Path = field(default_factory=lambda: Path("data/videos/sample.mp4"))
    active_section: SectionName = "live"
    session_id: uuid.UUID = field(default_factory=uuid.uuid4)

    auth_token: str | None = None
    logged_in_user: str | None = None
    logged_in_role: str | None = None

    spots: list[dict] = field(default_factory=list)
    spot_states: dict[str, str] = field(default_factory=dict)
    detections: list[VehicleDetection] | None = None

    model_label: str = "MLflow @champion"
    speed_label: str = "1x"
    playing: bool = True
    auto_restart: bool = True
    mqtt_enabled: bool = True
    mqtt_connected: bool = False

    video_time_sec: float = 0.0
    inference_ms: int = 0
    status_text: str = "Ready"
    latest_frame: np.ndarray | None = None
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def spot_zones(self) -> list[SpotZone]:
        """Snapshot spots as SpotZone objects so background inference never races with edits."""
        with self.lock:
            return spots_to_zones(self.spots)

    def summary(self, zones: list[SpotZone] | None = None) -> tuple[int, int, int, str]:
        """Aggregate `(total, occupied, vacant, rate)` consistently without counting unknown as vacant (R9)."""
        with self.lock:
            active_zones = zones if zones is not None else spots_to_zones(self.spots)
            occ, vac, rate = summarize_states(active_zones, self.spot_states)
            return len(active_zones), occ, vac, rate
