from pathlib import Path

import cv2
import numpy as np

from mlflow_eval.evaluate import (
    compute_classification_metrics,
    log_result_to_mlflow,
    save_confusion_matrix_plot,
)
from vision_service.annotator import FrameAnnotator
from vision_service.capture import StreamCapture
from vision_service.detector import (
    SpotZone,
    VehicleDetection,
    ZoneIoUMatcher,
    compute_overlap_score,
)


def test_compute_overlap_score_iou_and_spot_cover():
    spot_poly = [[0, 0], [100, 0], [100, 100], [0, 100]]
    # Exact match -> 1.0
    assert compute_overlap_score(spot_poly, (0, 0, 100, 100), mode="iou") == 1.0
    # Disjoint -> 0.0
    assert compute_overlap_score(spot_poly, (200, 200, 300, 300), mode="iou") == 0.0
    # Large truck covering whole spot -> spot_cover = 1.0 while IoU < 1.0
    assert compute_overlap_score(spot_poly, (0, 0, 200, 100), mode="spot_cover") == 1.0
    assert compute_overlap_score(spot_poly, (0, 0, 200, 100), mode="iou") == 0.5


def test_zone_iou_matcher_occupied_and_vacant_r2():
    spots = [
        SpotZone(spot_id="P-01", polygon=[[10, 10], [110, 10], [110, 110], [10, 110]]),
        SpotZone(spot_id="P-02", polygon=[[200, 10], [300, 10], [300, 110], [200, 110]]),
    ]
    vehicles = [
        VehicleDetection(bbox=(15, 15, 105, 105), confidence=0.91, class_id=2, class_name="car"),
        # Grazing P-02 edge only slightly (IoU < 0.25)
        VehicleDetection(bbox=(295, 10, 380, 110), confidence=0.88, class_id=2, class_name="car"),
    ]

    preds = ZoneIoUMatcher(iou_threshold=0.25).match(spots, vehicles)
    by_id = {p.spot_id: p for p in preds}

    assert by_id["P-01"].state == "occupied"
    assert by_id["P-01"].overlap_score > 0.7
    assert by_id["P-02"].state == "vacant"
    assert by_id["P-02"].overlap_score < 0.25


def test_frame_annotator_renders_and_encodes_jpeg_r3_r9():
    frame = np.zeros((240, 400, 3), dtype=np.uint8)
    spots = [
        SpotZone(spot_id="P-01", polygon=[[20, 70], [120, 70], [120, 180], [20, 180]]),
        SpotZone(spot_id="P-02", polygon=[[150, 70], [250, 70], [250, 180], [150, 180]]),
    ]
    annotator = FrameAnnotator()

    out_known = annotator.annotate(frame, spots, {"P-01": "occupied", "P-02": "vacant"})
    assert out_known.shape == frame.shape
    jpg = annotator.encode_jpeg(out_known)
    assert jpg[:2] == b"\xff\xd8"  # JPEG magic bytes

    out_unknown = annotator.annotate(frame, spots, {"P-01": "occupied", "P-02": "unknown"})
    assert out_unknown.shape == frame.shape


def test_stream_capture_reads_mp4_frames(tmp_path: Path):
    video_path = tmp_path / "tiny.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(6):
        img = np.full((120, 160, 3), i * 30, dtype=np.uint8)
        writer.write(img)
    writer.release()

    packets = list(StreamCapture(str(video_path), source_type="mp4", frame_step=2).iter_frames())
    assert len(packets) == 3
    assert [p.frame_index for p in packets] == [0, 2, 4]
    assert packets[0].video_time_sec is not None


def test_evaluation_gate_f1_threshold_r15(tmp_path: Path):
    y_true = ["occupied"] * 10 + ["vacant"] * 10
    y_pred_pass = ["occupied"] * 9 + ["vacant"] + ["vacant"] * 10  # F1 = 18/19 = 0.9474
    res_pass = compute_classification_metrics(y_true, y_pred_pass, f1_gate=0.90)
    assert res_pass.passed_gate is True
    assert res_pass.f1_occupied >= 0.90

    y_pred_fail = ["occupied"] * 6 + ["vacant"] * 4 + ["vacant"] * 10  # F1 = 0.75
    res_fail = compute_classification_metrics(y_true, y_pred_fail, f1_gate=0.90)
    assert res_fail.passed_gate is False

    cm_img = save_confusion_matrix_plot(res_pass.confusion_matrix, tmp_path / "cm.png")
    assert cm_img.exists() and cm_img.stat().st_size > 0

    run_id = log_result_to_mlflow(
        result=res_pass,
        model_path="nonexistent_weights.pt",
        iou_threshold=0.25,
        conf_threshold=0.25,
        overlap_mode="iou",
        f1_gate=0.90,
        tracking_uri=tmp_path.joinpath("mlruns").as_uri(),
        experiment_name="test-parking-eval",
        model_name="parking-yolo-test",
        register_on_pass=False,
    )
    assert run_id is not None
