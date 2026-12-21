"""Spot loading, binary mask import, local persistence, and PostgreSQL sync."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from desktop_front_app.state import AppState, append_spot_rect
from vision_service.config import VisionSettings
from vision_service.predictors import SpotZone
from vision_service.spot_helpers import (
    extract_spots_from_mask,
    load_spot_zones,
    persist_spots,
    push_spots_to_backend,
    spots_to_mask,
)


def load_initial_spots(backend_url: str, video_path: Path) -> list[SpotZone]:
    """Load active spots from backend API, falling back to local `spots.json`."""
    return load_spot_zones(backend_url, fallback_dir=video_path.parent)


def read_first_frame(video_path: Path) -> np.ndarray:
    """Decode frame 1 of an MP4 video for interactive spot drawing."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Could not read frame 1 from {video_path}")
    return frame


class SpotsIOService:
    """Manages loading, editing, and persisting parking spots across disk & FastAPI."""

    def __init__(self, cfg: VisionSettings, state: AppState) -> None:
        """Bind backend config and shared state so spot edits persist across disk and PostgreSQL."""
        self.cfg = cfg
        self.state = state

    def load_for_video(self, video_path: Path, http_client: Any = None) -> list[dict]:
        """Load spots from FastAPI, seeding PostgreSQL from local files if DB is empty on first run."""
        with self.state.lock:
            token = self.state.auth_token
        zones = load_spot_zones(
            self.cfg.backend_api_url,
            fallback_dir=video_path.parent,
            http_client=http_client,
            token=token,
            username=self.cfg.admin_username,
            password=self.cfg.admin_password,
            sync_if_empty=True,
        )
        spots = [{"spot_id": z.spot_id, "polygon": z.polygon} for z in zones]
        with self.state.lock:
            self.state.spots = spots
            self.state.spot_states = {}
            self.state.detections = None
        return spots

    def reset_spots(self, push_backend: bool = True, http_client: Any = None) -> bool:
        """Clear active spots in memory and PostgreSQL when switching to a new video."""
        with self.state.lock:
            self.state.spots = []
            self.state.spot_states = {}
            self.state.detections = None
            self.state.latest_frame = None
            token = self.state.auth_token
        if not push_backend:
            return False
        return push_spots_to_backend(
            [],
            self.cfg.backend_api_url,
            username=self.cfg.admin_username,
            password=self.cfg.admin_password,
            http_client=http_client,
            token=token,
        )

    def persist_current(self, frame_width: int, frame_height: int, auto_push: bool = True) -> tuple[Path, Path, bool]:
        """Save `spots.json` + `mask.png` locally and sync PostgreSQL using the active JWT session."""
        with self.state.lock:
            spots_copy = [dict(s) for s in self.state.spots]
            out_dir = self.state.video_path.parent
            token = self.state.auth_token

        return persist_spots(
            spots=spots_copy,
            out_dir=out_dir,
            frame_width=frame_width,
            frame_height=frame_height,
            backend_url=self.cfg.backend_api_url,
            username=self.cfg.admin_username,
            password=self.cfg.admin_password,
            auto_push=auto_push,
            token=token,
        )

    def _push_with_token(
        self,
        spots: list[dict],
        token: str,
        http_client: Any = None,
    ) -> bool:
        """Push updated spots with the logged-in user's JWT so backend R14 permissions are enforced."""
        return push_spots_to_backend(
            spots,
            self.cfg.backend_api_url,
            http_client=http_client,
            token=token,
        )

    def add_rect(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        frame_width: int,
        frame_height: int,
        auto_push: bool = True,
    ) -> dict | None:
        """Add a dragged spot box and auto-save immediately so no drawn spots are lost."""
        with self.state.lock:
            added = append_spot_rect(self.state.spots, x1, y1, x2, y2)
        if added is not None:
            self.persist_current(frame_width, frame_height, auto_push=auto_push)
        return added

    def undo_last(self, frame_width: int, frame_height: int, auto_push: bool = True) -> dict | None:
        """Remove the last drawn spot and re-sync disk + DB so corrections persist right away."""
        with self.state.lock:
            if not self.state.spots:
                return None
            removed = self.state.spots.pop()
            self.state.spot_states.pop(removed["spot_id"], None)
        self.persist_current(frame_width, frame_height, auto_push=auto_push)
        return removed

    def clear_all(self, frame_width: int, frame_height: int, auto_push: bool = True) -> int:
        """Reset all spots for the active view so users can cleanly redraw after camera changes."""
        with self.state.lock:
            count = len(self.state.spots)
            self.state.spots.clear()
            self.state.spot_states.clear()
        if count > 0:
            self.persist_current(frame_width, frame_height, auto_push=auto_push)
        return count

    def import_mask(self, mask_path: Path, auto_push: bool = True) -> tuple[list[dict], bool]:
        """Extract spots from a binary PNG mask so existing datasets onboard in one action."""
        spots, width, height = extract_spots_from_mask(mask_path)
        with self.state.lock:
            self.state.spots = spots
            self.state.spot_states = {}
        _, _, synced = self.persist_current(width, height, auto_push=auto_push)
        return spots, synced

    def export_mask_image(self, output_path: Path, frame_width: int, frame_height: int) -> Path:
        """Render current spots into a binary PNG mask image at the user-selected destination."""
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Frame dimensions must be positive")
        with self.state.lock:
            spots_copy = [dict(s) for s in self.state.spots]
        target = Path(output_path)
        if not target.suffix:
            target = target.with_suffix(".png")
        mask = spots_to_mask(spots_copy, width=frame_width, height=frame_height)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(target), mask):
            raise RuntimeError(f"Could not write mask image: {target}")
        return target
