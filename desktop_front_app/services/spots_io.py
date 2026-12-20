"""Spot loading, binary mask import, local persistence, and PostgreSQL sync."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import httpx
import numpy as np

from desktop_front_app.state import AppState, append_spot_rect
from vision_service.config import VisionSettings
from vision_service.predictors import SpotZone
from vision_service.spot_helpers import (
    extract_spots_from_mask,
    persist_spots,
    save_spots_locally,
)

logger = logging.getLogger(__name__)


def load_initial_spots(backend_url: str, video_path: Path) -> list[SpotZone]:
    """Load active spots from backend API, falling back to local `spots.json`."""
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(f"{backend_url.rstrip('/')}/api/spots")
            resp.raise_for_status()
            items = resp.json()
            if items:
                return [SpotZone(spot_id=s["spot_id"], polygon=s["polygon"]) for s in items]
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        logger.info("Backend spots unavailable (%s); checking local spots.json", exc)

    local_file = video_path.parent / "spots.json"
    if local_file.is_file():
        raw = json.loads(local_file.read_text(encoding="utf-8"))
        items = raw["spots"] if isinstance(raw, dict) and "spots" in raw else raw
        return [SpotZone(spot_id=s["spot_id"], polygon=s["polygon"]) for s in items]
    return []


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

    def load_for_video(self, video_path: Path) -> list[dict]:
        """Load spots from FastAPI backend with fallback to local `spots.json`."""
        zones = load_initial_spots(self.cfg.backend_api_url, video_path)
        spots = [{"spot_id": z.spot_id, "polygon": z.polygon} for z in zones]
        with self.state.lock:
            self.state.spots = spots
            self.state.spot_states = {}
            self.state.detections = None
        return spots

    def persist_current(self, frame_width: int, frame_height: int, auto_push: bool = True) -> tuple[Path, Path, bool]:
        """Save `spots.json` + `mask.png` locally and sync PostgreSQL using the active JWT session."""
        with self.state.lock:
            spots_copy = [dict(s) for s in self.state.spots]
            out_dir = self.state.video_path.parent
            token = self.state.auth_token

        if auto_push and token:
            spots_path, mask_path = save_spots_locally(spots_copy, out_dir, frame_width, frame_height)
            synced = self._push_with_token(spots_copy, token)
            return spots_path, mask_path, synced

        spots_path, mask_path, synced = persist_spots(
            spots=spots_copy,
            out_dir=out_dir,
            frame_width=frame_width,
            frame_height=frame_height,
            backend_url=self.cfg.backend_api_url,
            username=self.cfg.admin_username,
            password=self.cfg.admin_password,
            auto_push=auto_push,
        )
        return spots_path, mask_path, synced

    def _push_with_token(
        self,
        spots: list[dict],
        token: str,
        http_client: httpx.Client | None = None,
    ) -> bool:
        """Push updated spots with the logged-in user's JWT so backend R14 permissions are enforced."""
        base = self.cfg.backend_api_url.rstrip("/")
        own_client = http_client is None
        client = http_client or httpx.Client(timeout=5.0)
        try:
            resp = client.put(
                f"{base}/api/spots",
                json={"spots": spots},
                headers={"Authorization": f"Bearer {token}"},
            )
            return resp.status_code == 200
        except httpx.HTTPError as exc:
            logger.warning("Failed pushing spots with active token (%s); saved locally only", exc)
            return False
        finally:
            if own_client:
                client.close()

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
