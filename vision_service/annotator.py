from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np

from vision_service.predictors import SpotZone, VehicleDetection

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
        canvas = frame.copy()

        if vehicles:
            for veh in vehicles:
                if veh.polygon:
                    vpts = np.array(veh.polygon, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(canvas, [vpts], isClosed=True, color=(245, 158, 11), thickness=1)
                else:
                    x1, y1, x2, y2 = (int(v) for v in veh.bbox)
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), (245, 158, 11), 1)

        occupied_count = 0
        vacant_count = 0
        unknown_count = 0

        for spot in spots:
            state = states.get(spot.spot_id, "unknown")
            if state == "occupied":
                occupied_count += 1
            elif state == "vacant":
                vacant_count += 1
            else:
                unknown_count += 1

            color = STATE_COLORS.get(state, STATE_COLORS["unknown"])
            pts = np.array(spot.polygon, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)

            label_x = int(pts[0][0][0])
            label_y = max(18, int(pts[0][0][1]) - 6)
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

        total = len(spots)
        if unknown_count > 0 or total == 0:
            banner = f"Occupied: {occupied_count} | Free: {vacant_count} | Unknown: {unknown_count} | Rate: N/A"
        else:
            rate = round(100.0 * occupied_count / total, 1)
            banner = f"Occupied: {occupied_count}/{total} | Free: {vacant_count} | Rate: {rate}%"

        cv2.rectangle(canvas, (12, 12), (min(canvas.shape[1] - 12, 680), 50), (15, 23, 42), -1)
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
        return canvas


class AnnotatedVideoWriter:
    """Lazy MP4 writer saving one clean annotated demo pass without unbounded growth."""

    # Remember the export path and frame rate until the first frame supplies the size.
    def __init__(self, out_path: str | Path, fps: float = 5.0) -> None:
        self.out_path = Path(out_path)
        self.fps = fps
        self._writer: cv2.VideoWriter | None = None

    # Open the MP4 on the first frame, then append each annotated frame.
    def write(self, frame: np.ndarray) -> None:
        if self._writer is None:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            h, w = frame.shape[:2]
            self._writer = cv2.VideoWriter(
                str(self.out_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps,
                (w, h),
            )
        self._writer.write(frame)

    # Release the writer so OpenCV can finish the MP4 file.
    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
