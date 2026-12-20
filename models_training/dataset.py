"""Sample MP4 frames + mask into a test manifest (`manifest.json`) for YOLO evaluation."""
import argparse
import json
from pathlib import Path

import cv2

from vision_service.annotator import FrameAnnotator
from vision_service.predictors import SpotZone, YOLOPredictor
from vision_service.spot_helpers import extract_spots_from_mask


def build_test_manifest(
    video_path: Path,
    mask_path: Path,
    out_dir: Path,
    num_frames: int = 5,
    prelabel_model: str | None = None,
    conf_threshold: float = 0.20,
    iou_threshold: float = 0.25,
    overlap_mode: str = "iou",
) -> Path:
    """Sample frames from an MP4 + camera mask so `evaluate.py` benchmarks YOLO reproducibly."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    spots_raw, mask_w, mask_h = extract_spots_from_mask(mask_path)
    if not spots_raw:
        raise ValueError(f"No parking spot regions found in mask: {mask_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    count = max(1, min(num_frames, total_frames))
    indices = sorted({int(i * (total_frames - 1) / max(1, count - 1)) for i in range(count)})

    predictor = (
        YOLOPredictor(
            model_path=prelabel_model,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            overlap_mode=overlap_mode,  # type: ignore[arg-type]
        )
        if prelabel_model
        else None
    )
    annotator = FrameAnnotator()
    spot_zones = [SpotZone(spot_id=s["spot_id"], polygon=s["polygon"]) for s in spots_raw]

    samples: list[dict] = []
    try:
        for frame_idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            fh, fw = frame.shape[:2]
            if (fw, fh) != (mask_w, mask_h):
                frame = cv2.resize(frame, (mask_w, mask_h), interpolation=cv2.INTER_LINEAR)

            frame_name = f"frame_{frame_idx:06d}.jpg"
            frame_rel = f"frames/{frame_name}"
            cv2.imwrite(str(out_dir / frame_rel), frame)

            if predictor is not None:
                preds = predictor.predict(frame, spot_zones)
                labels = {p.spot_id: p.state for p in preds}
                preview = annotator.annotate(frame, spot_zones, labels, predictor.last_detections)
                cv2.imwrite(str(frames_dir / f"review_{frame_name}"), preview)
            else:
                labels = {s["spot_id"]: "vacant" for s in spots_raw}

            samples.append({"image_path": frame_rel, "labels": labels})
    finally:
        cap.release()

    manifest = {
        "labels_note": (
            "Draft labels from YOLO prelabeling — visually verify review_*.jpg before "
            "treating this manifest as independent R15 ground truth."
            if prelabel_model
            else "Placeholder 'vacant' labels — replace with true 'occupied'/'vacant' labels per spot."
        ),
        "spots": spots_raw,
        "samples": samples,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def main() -> int:
    """CLI entrypoint to generate evaluation frames and draft manifest from an MP4 + mask."""
    parser = argparse.ArgumentParser(description="Prepare evaluation manifest from video + mask")
    parser.add_argument("--video", default="data/videos/sample.mp4")
    parser.add_argument("--mask", default="data/videos/mask_1920_1080.png")
    parser.add_argument("--out-dir", default="models_training/dataset")
    parser.add_argument("--num-frames", type=int, default=5)
    parser.add_argument("--prelabel", default=None, help="Optional YOLO weights for draft review labels")
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--iou", type=float, default=0.25)
    parser.add_argument("--overlap-mode", choices=["iou", "spot_cover"], default="iou")
    args = parser.parse_args()

    out = build_test_manifest(
        video_path=Path(args.video),
        mask_path=Path(args.mask),
        out_dir=Path(args.out_dir),
        num_frames=args.num_frames,
        prelabel_model=args.prelabel,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        overlap_mode=args.overlap_mode,
    )
    print(f"Wrote manifest to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
