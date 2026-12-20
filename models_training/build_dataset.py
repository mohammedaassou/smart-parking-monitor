"""Build evaluation `frames/`, spot crops (`empty/`, `not_empty/`), and `manifest.json` from an MP4 + spots/mask."""
import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from vision_service.annotator import FrameAnnotator
from vision_service.predictors import SpotZone, YOLOPredictor, crop_spot_bgr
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


def load_spots_definition(
    *,
    mask_path: Path | None = None,
    spots_path: Path | None = None,
    default_size: tuple[int, int] | None = None,
) -> tuple[list[dict], int | None, int | None]:
    """Load parking spot polygons uniformly from either `spots.json` or binary `mask.png`."""
    if spots_path is not None:
        raw = json.loads(spots_path.read_text(encoding="utf-8"))
        items = raw["spots"] if isinstance(raw, dict) and "spots" in raw else raw
        spots_raw = [{"spot_id": s["spot_id"], "polygon": s["polygon"]} for s in items]
        width = raw.get("frame_width") if isinstance(raw, dict) else None
        height = raw.get("frame_height") if isinstance(raw, dict) else None
        if (width is None or height is None) and default_size is not None:
            width, height = default_size
        return spots_raw, width, height

    if mask_path is not None:
        return extract_spots_from_mask(mask_path)

    raise ValueError("Provide either mask_path or spots_path")


def _select_frame_indices(total_frames: int, num_frames: int, frame_step: int | None) -> list[int]:
    """Choose either every `frame_step` frames or `num_frames` evenly spaced frame indices."""
    if frame_step is not None and frame_step > 0:
        return list(range(0, total_frames, frame_step))
    count = max(1, min(num_frames, total_frames))
    return sorted({int(i * (total_frames - 1) / max(1, count - 1)) for i in range(count)})


def build_dataset(
    video_path: Path,
    out_dir: Path,
    *,
    mask_path: Path | None = None,
    spots_path: Path | None = None,
    num_frames: int = 5,
    frame_step: int | None = None,
    prelabel_model: str | None = None,
    conf_threshold: float = 0.20,
    iou_threshold: float = 0.25,
    overlap_mode: str = "iou",
    export_crops: bool | None = None,
) -> Path:
    """Create `frames/`, optional spot crops (`empty/`, `not_empty/`), and `manifest.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or None
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or None
    spots_raw, target_w, target_h = load_spots_definition(
        mask_path=mask_path,
        spots_path=spots_path,
        default_size=(vid_w, vid_h) if (vid_w and vid_h) else None,
    )
    if not spots_raw:
        cap.release()
        raise ValueError("No parking spot regions found in the provided mask or spots.json")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    indices = _select_frame_indices(total_frames, num_frames, frame_step)

    model_weights = prelabel_model or None
    should_export_crops = bool(model_weights) if export_crops is None else export_crops
    predictor = (
        YOLOPredictor(
            model_path=model_weights,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            overlap_mode=overlap_mode,  # type: ignore[arg-type]
        )
        if model_weights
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
            if target_w and target_h and (fw, fh) != (target_w, target_h):
                frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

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

            if should_export_crops:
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
            "Draft labels from YOLO prelabeling — visually verify review_*.jpg before "
            "treating this manifest as independent R15 ground truth."
            if model_weights
            else "Placeholder 'vacant' labels — replace with true 'occupied'/'vacant' labels per spot."
        ),
        "spots": spots_raw,
        "samples": samples,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI options to build frames, spot crops (`empty/`, `not_empty/`), and `manifest.json`."""
    parser = argparse.ArgumentParser(
        description="Build dataset frames, spot crops (empty/ and not_empty/), and manifest.json",
    )
    parser.add_argument("--video", default="data/videos/sample.mp4", help="Input MP4 video path")
    parser.add_argument("--mask", default="data/videos/mask_1920_1080.png", help="Binary camera mask PNG")
    parser.add_argument("--spots", default=None, help="Optional spots.json (overrides --mask if provided)")
    parser.add_argument("--out-dir", default="models_training/dataset", help="Output dataset directory")
    parser.add_argument("--num-frames", type=int, default=5, help="Evenly spaced frames to sample")
    parser.add_argument("--frame-step", type=int, default=None, help="Sample 1 frame every N frames (overrides --num-frames)")
    parser.add_argument(
        "--model",
        "--prelabel",
        dest="model",
        default="yolov8n-obb.pt",
        help="YOLO weights for draft labels & crop sorting (pass '' to skip YOLO)",
    )
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--iou", type=float, default=0.25)
    parser.add_argument("--overlap-mode", choices=["iou", "spot_cover"], default="iou")
    parser.add_argument(
        "--crops",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Export cropped spot patches into empty/ and not_empty/ (enabled by default with --model)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint to generate dataset frames, spot crops, and `manifest.json`."""
    args = parse_args(argv)
    out = build_dataset(
        video_path=Path(args.video),
        out_dir=Path(args.out_dir),
        mask_path=Path(args.mask) if args.mask else None,
        spots_path=Path(args.spots) if args.spots else None,
        num_frames=args.num_frames,
        frame_step=args.frame_step,
        prelabel_model=args.model or None,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        overlap_mode=args.overlap_mode,
        export_crops=args.crops,
    )
    print(f"Built dataset manifest at {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
