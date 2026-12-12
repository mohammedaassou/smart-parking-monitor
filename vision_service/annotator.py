from collections.abc import Mapping

import cv2
import numpy as np

from vision_service.detector import SpotZone, VehicleDetection

# BGR colors for OpenCV drawing
STATE_COLORS: dict[str, tuple[int, int, int]] = {
    "vacant": (94, 197, 34),     # Green
    "occupied": (68, 68, 239),   # Red
    "unknown": (175, 163, 156),  # Gray
}


class FrameAnnotator:
    """Draws spot polygons, states, vehicle boxes, and summary banner (R3, R9)."""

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

    @staticmethod
    def encode_jpeg(frame: np.ndarray, quality: int = 80) -> bytes:
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise RuntimeError("Failed to encode frame as JPEG")
        return buf.tobytes()
