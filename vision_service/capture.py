import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone

import cv2
import numpy as np


@dataclass(slots=True)
class FramePacket:
    """Single video frame with capture timestamps (R2, R6)."""

    frame: np.ndarray
    frame_index: int
    video_time_sec: float | None
    observed_at: datetime


class StreamCapture:
    """Reads frames from recorded MP4 (V1) or live RTSP/HTTP stream (V2)."""

    # Store the source and clamp the interval to at least one frame.
    def __init__(self, source_uri: str, source_type: str = "mp4", frame_step: int = 15) -> None:
        self.source_uri = source_uri
        self.source_type = source_type
        self.frame_step = max(1, frame_step)
        self.last_frame_at: float | None = None

    # Yield every Nth frame with its video position and the UTC time it was read.
    def iter_frames(self, loop_mp4: bool = False) -> Iterator[FramePacket]:
        cap = cv2.VideoCapture(self.source_uri)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video source: {self.source_uri}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_index = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    if loop_mp4 and self.source_type == "mp4":
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        frame_index = 0
                        continue
                    break

                self.last_frame_at = time.monotonic()
                if frame_index % self.frame_step == 0:
                    pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                    video_time_sec = (
                        float(pos_msec) / 1000.0
                        if pos_msec and pos_msec > 0
                        else frame_index / float(fps)
                    )
                    yield FramePacket(
                        frame=frame,
                        frame_index=frame_index,
                        video_time_sec=round(video_time_sec, 3) if self.source_type == "mp4" else None,
                        observed_at=datetime.now(timezone.utc),
                    )
                frame_index += 1
        finally:
            cap.release()
