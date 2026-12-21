"""Build evaluation `frames/`, optional spot crops, and `manifest.json` from an MP4 + binary `mask.png`."""
import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from vision_service.predictors import (
    SpotZone,
    YOLOPredictor,
    crop_spot_bgr,
)
from vision_service.spot_helpers import extract_spots_from_mask


def export_spot_crops(
    frame: np.ndarray,
    spots: list[SpotZone],
    states: dict[str, str],
    out_dir: Path,
    prefix: str,
) -> dict[str, int]:
    """Crop each spot polygon's bounding box into `out_dir/empty` or `out_dir/not_empty`."""
    folders = {
        "vacant": out_dir / "empty",
        "occupied": out_dir / "not_empty",
    }
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)

    counts = {"vacant": 0, "occupied": 0}
    for spot in spots:
        state = states.get(spot.spot_id)
        if state not in folders:
            continue
        crop = crop_spot_bgr(frame, spot.polygon)
        if crop is None:
            continue

        output_path = folders[state] / f"{prefix}_{spot.spot_id}.jpg"
        if not cv2.imwrite(str(output_path), crop):
            raise OSError(f"Could not save crop to {output_path}")
        counts[state] += 1

    return counts


def _select_frame_indices(total_frames: int, num_frames: int, frame_step: int | None) -> list[int]:
    """Choose either every `frame_step` frames or `num_frames` evenly spaced frame indices."""
    if frame_step is not None and frame_step > 0:
        return list(range(0, total_frames, frame_step))
    count = max(1, min(num_frames, total_frames))
    return sorted(set(np.linspace(0, max(0, total_frames - 1), count, dtype=int).tolist()))


def build_dataset(
    video_path: Path,
    out_dir: Path,
    *,
    mask_path: Path,
    num_frames: int = 5,
    frame_step: int | None = None,
    export_crops: bool = False,
    prelabel_model: str | None = None,
    conf_threshold: float = 0.20,
    iou_threshold: float = 0.25,
) -> Path:
    """Create `frames/`, optional spot crops, and `manifest.json` from an MP4 and binary `mask.png`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    spots_raw, target_w, target_h = extract_spots_from_mask(mask_path)
    if not spots_raw:
        raise ValueError(f"No parking spot regions found in mask: {mask_path}")

    predictor = (
        YOLOPredictor(model_path=prelabel_model, conf_threshold=conf_threshold, iou_threshold=iou_threshold)
        if prelabel_model
        else None
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    indices = _select_frame_indices(total_frames, num_frames, frame_step)
    spot_zones = [SpotZone(spot_id=s["spot_id"], polygon=s["polygon"]) for s in spots_raw]

    samples: list[dict] = []
    try:
        for frame_idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            fh, fw = frame.shape[:2]
            if target_w and target_h and (fw, fh) != (target_w, target_h):
                frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

            frame_name = f"frame_{frame_idx:06d}.jpg"
            frame_rel = f"frames/{frame_name}"
            cv2.imwrite(str(out_dir / frame_rel), frame)

            if predictor is not None:
                preds = predictor.predict(frame, spot_zones)
                labels = {p.spot_id: p.state for p in preds}
            else:
                labels = {s["spot_id"]: "vacant" for s in spots_raw}
            if export_crops:
                export_spot_crops(
                    frame=frame,
                    spots=spot_zones,
                    states=labels,
                    out_dir=out_dir,
                    prefix=f"{video_path.stem}_{frame_idx:06d}",
                )

            samples.append({"image_path": frame_rel, "labels": labels})
    finally:
        cap.release()

    manifest = {
        "labels_note": (
            f"Draft labels pre-filled by YOLO ({prelabel_model}) — review before evaluation."
            if prelabel_model
            else "Placeholder 'vacant' labels — replace with true 'occupied'/'vacant' labels per spot."
        ),
        "spots": spots_raw,
        "samples": samples,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI options to build frames, optional spot crops, and `manifest.json` from a mask."""
    parser = argparse.ArgumentParser(
        description="Build dataset frames and manifest.json from a video and binary mask PNG",
    )
    parser.add_argument("--video", default="data/videos/default/sample.mp4", help="Input MP4 video path")
    parser.add_argument("--mask", default="data/videos/default/mask.png", help="Binary camera mask PNG")
    parser.add_argument("--out-dir", default="models_training/dataset", help="Output dataset directory")
    parser.add_argument("--num-frames", type=int, default=5, help="Evenly spaced frames to sample")
    parser.add_argument(
        "--frame-step",
        type=int,
        default=None,
        help="Sample 1 frame every N frames (overrides --num-frames)",
    )
    parser.add_argument(
        "--crops",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also export cropped spot patches into empty/ and not_empty/",
    )
    parser.add_argument(
        "--prelabel",
        default=None,
        help="Optional YOLO weights path (e.g. yolov8n-obb.pt) to auto-fill draft labels and sort crops",
    )
    parser.add_argument("--conf", type=float, default=0.20, help="YOLO confidence threshold for --prelabel")
    parser.add_argument("--iou", type=float, default=0.25, help="YOLO IoU threshold for --prelabel")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint to generate dataset frames and `manifest.json`."""
    args = parse_args(argv)
    out = build_dataset(
        video_path=Path(args.video),
        out_dir=Path(args.out_dir),
        mask_path=Path(args.mask),
        num_frames=args.num_frames,
        frame_step=args.frame_step,
        export_crops=args.crops,
        prelabel_model=args.prelabel,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
    )
    print(f"Built dataset manifest at {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
