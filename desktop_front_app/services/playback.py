"""Wall-clock synchronized 1x video playback controller for Flet live rendering."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from desktop_front_app.state import AppState


def parse_speed_label(label: str) -> float:
    """Parse a toolbar speed label like `'1x'` or `'0.5x'` into a positive multiplier."""
    cleaned = label.strip().lower().rstrip("x")
    try:
        value = float(cleaned)
    except ValueError:
        return 1.0
    return max(0.1, min(value, 8.0))


def compute_playback_step(
    frame_idx: int,
    fps: float,
    wall_elapsed_sec: float,
    start_video_sec: float = 0.0,
    speed: float = 1.0,
) -> tuple[int, int]:
    """Return `(frames_to_grab, wait_ms)` to keep video playback locked to real-time speed."""
    safe_fps = fps if 1.0 <= fps <= 120.0 else 25.0
    safe_speed = max(0.1, float(speed))
    target_vsec = max(0.0, start_video_sec) + max(0.0, wall_elapsed_sec) * safe_speed
    target_frame_idx = int(target_vsec * safe_fps)

    if target_frame_idx < frame_idx:
        remaining_video_sec = (frame_idx / safe_fps) - target_vsec
        wait_ms = max(1, int((remaining_video_sec / safe_speed) * 1000))
        return -1, wait_ms

    frames_to_grab = target_frame_idx - frame_idx
    next_due_vsec = (target_frame_idx + 1) / safe_fps
    wait_ms = max(1, int(((next_due_vsec - target_vsec) / safe_speed) * 1000))
    return frames_to_grab, wait_ms


class VideoPlaybackService:
    """Reads MP4 frames synced to wall-clock speed (`1x` default, `0.5x`..`2x`)."""

    def __init__(self, state: AppState, max_display_fps: float = 30.0) -> None:
        """Track capture handles, display cap, and wall-clock anchors so playback stays fluid at 1x speed."""
        self.state = state
        self._cap: cv2.VideoCapture | None = None
        self._fps: float = 25.0
        self._max_display_fps: float = max(1.0, float(max_display_fps))
        self._frame_idx: int = 0
        self._wall_anchor: float = time.monotonic()
        self._video_anchor: float = 0.0
        self._last_render_wall: float = 0.0
        self._speed: float = parse_speed_label(state.speed_label)

    @property
    def fps(self) -> float:
        """Expose clamped video FPS so callers can inspect playback cadence safely."""
        return self._fps

    def open_video(self, path: Path) -> None:
        """Open MP4 and reset wall-clock anchor so every video starts smoothly at 1x speed."""
        self.close()
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {path}")
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        self._cap = cap
        self._fps = raw_fps if 1.0 <= raw_fps <= 120.0 else 25.0
        self._frame_idx = 0
        self.reset_clock(0.0)
        with self.state.lock:
            self.state.video_path = path
            self.state.video_time_sec = 0.0

    def reset_clock(self, video_sec: float = 0.0) -> None:
        """Re-anchor wall clock to video time so pauses or speed changes never cause frame jumps."""
        self._video_anchor = max(0.0, float(video_sec))
        self._wall_anchor = time.monotonic()
        self._last_render_wall = 0.0

    def set_playing(self, playing: bool) -> None:
        """Pause or resume playback while preserving the exact video timestamp."""
        with self.state.lock:
            self.state.playing = playing
            current_sec = self.state.video_time_sec
        if playing:
            self.reset_clock(self._video_anchor)
        else:
            self._video_anchor = current_sec

    def set_speed(self, speed_label: str) -> None:
        """Apply a new playback multiplier cleanly from the current video position."""
        self._speed = parse_speed_label(speed_label)
        with self.state.lock:
            self.state.speed_label = speed_label
            current_sec = self.state.video_time_sec
        self.reset_clock(current_sec)

    def restart(self) -> None:
        """Rewind capture to frame 0 and clear stale detections so loops start cleanly."""
        if self._cap is not None:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._frame_idx = 0
        self.reset_clock(0.0)
        with self.state.lock:
            self.state.video_time_sec = 0.0
            self.state.detections = None

    def _restart_at_eof(self) -> tuple[bool, np.ndarray | None]:
        """Rewind or reopen video at EOF so auto-restart works even when codecs refuse seeking."""
        self.restart()
        if self._cap is not None:
            ok, frame = self._cap.read()
            if ok and frame is not None:
                return True, frame

        # Fallback: re-open VideoCapture cleanly when a container rejects post-EOF seek.
        if self.state.video_path.is_file():
            self.open_video(self.state.video_path)
            if self._cap is not None:
                ok, frame = self._cap.read()
                return bool(ok and frame is not None), frame
        return False, None

    def next_frame_if_due(self) -> tuple[np.ndarray | None, float, float]:
        """Return `(bgr_frame_or_None, video_sec, wait_sec)` keeping `1x` (or selected) pace."""
        if not self.state.playing or self._cap is None:
            return None, self.state.video_time_sec, 0.05

        now = time.monotonic()
        min_interval = 1.0 / self._max_display_fps
        if self._frame_idx > 0 and (now - self._last_render_wall) < min_interval:
            return None, self.state.video_time_sec, min_interval - (now - self._last_render_wall)

        wall_elapsed = now - self._wall_anchor
        grab_count, wait_ms = compute_playback_step(
            frame_idx=self._frame_idx,
            fps=self._fps,
            wall_elapsed_sec=wall_elapsed,
            start_video_sec=self._video_anchor,
            speed=self._speed,
        )
        if grab_count < 0:
            return None, self.state.video_time_sec, wait_ms / 1000.0

        ok = True
        if grab_count > int(self._fps):
            # Direct seek avoids multi-second grab loops if the UI momentarily stalled.
            target_idx = self._frame_idx + grab_count
            if self._cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx):
                self._frame_idx = target_idx
            else:
                ok = False
        else:
            for _ in range(grab_count):
                if not self._cap.grab():
                    ok = False
                    break
                self._frame_idx += 1

        frame = None
        if ok:
            ok, frame = self._cap.read()

        if not ok or frame is None:
            if not self.state.auto_restart:
                self.set_playing(False)
                return None, self.state.video_time_sec, 0.05
            ok, frame = self._restart_at_eof()

        if not ok or frame is None:
            return None, self.state.video_time_sec, 0.05

        pos_msec = self._cap.get(cv2.CAP_PROP_POS_MSEC)
        vsec = pos_msec / 1000.0 if pos_msec and pos_msec > 0 else self._frame_idx / self._fps
        self._frame_idx += 1
        self._last_render_wall = time.monotonic()

        with self.state.lock:
            self.state.latest_frame = frame
            self.state.video_time_sec = vsec

        next_due_wall = self._wall_anchor + ((self._frame_idx / self._fps) - self._video_anchor) / max(
            0.1, self._speed
        )
        sleep_sec = max(min_interval, next_due_wall - time.monotonic())
        return frame, vsec, sleep_sec

    def close(self) -> None:
        """Release the OpenCV handle so switching videos or quitting never leaks file descriptors."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
