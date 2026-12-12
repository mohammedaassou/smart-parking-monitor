"""Local CLI runner to test YOLO + IoU detection on a recorded video (Phase 3)."""
import argparse
import json
from pathlib import Path

import cv2

from vision_service.annotator import FrameAnnotator
from vision_service.capture import StreamCapture
from vision_service.detector import SpotZone, YOLODetector, ZoneIoUMatcher


def load_spots_from_json(path: Path) -> list[SpotZone]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw["spots"] if isinstance(raw, dict) and "spots" in raw else raw
    return [SpotZone(spot_id=item["spot_id"], polygon=item["polygon"]) for item in items]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLO + IoU detection on a video file")
    parser.add_argument("--video", required=True, help="Path to MP4 video or RTSP stream")
    parser.add_argument("--spots", required=True, help="Path to spots JSON file")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO weights path")
    parser.add_argument("--iou", type=float, default=0.25, help="IoU threshold")
    parser.add_argument("--step", type=int, default=15, help="Analyze every Nth frame")
    parser.add_argument("--output", default="", help="Optional output annotated MP4 path")
    args = parser.parse_args()

    spots = load_spots_from_json(Path(args.spots))
    detector = YOLODetector(model_path=args.model)
    matcher = ZoneIoUMatcher(iou_threshold=args.iou)
    annotator = FrameAnnotator()
    capture = StreamCapture(args.video, source_type="mp4", frame_step=args.step)

    writer = None
    try:
        for packet in capture.iter_frames():
            vehicles = detector.detect_vehicles(packet.frame)
            preds = matcher.match(spots, vehicles)
            states = {p.spot_id: p.state for p in preds}
            annotated = annotator.annotate(packet.frame, spots, states, vehicles)

            occ = sum(1 for p in preds if p.state == "occupied")
            print(f"[t={packet.video_time_sec}s] occupied={occ}/{len(spots)} vehicles={len(vehicles)}")

            if args.output:
                if writer is None:
                    h, w = annotated.shape[:2]
                    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (w, h))
                writer.write(annotated)
    finally:
        if writer is not None:
            writer.release()


if __name__ == "__main__":
    main()
