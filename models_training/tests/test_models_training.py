"""Unit tests for YOLO manifest generation, F1 evaluation gate, and MLflow tracking."""
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from models_training.dataset import build_test_manifest
from models_training.evaluate import (
    compute_classification_metrics,
    evaluate_manifest,
    log_result_to_mlflow,
    save_confusion_matrix_plot,
)
from vision_service.predictors import SpotPrediction


def test_build_test_manifest_and_benchmark_yolo_predictor(tmp_path: Path, monkeypatch):
    mask = np.zeros((100, 200), dtype=np.uint8)
    cv2.rectangle(mask, (10, 20), (60, 80), 255, thickness=-1)
    cv2.rectangle(mask, (100, 20), (150, 80), 255, thickness=-1)
    mask_path = tmp_path / "mask.png"
    cv2.imwrite(str(mask_path), mask)

    video_path = tmp_path / "lot.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (200, 100))
    for i in range(4):
        writer.write(np.full((100, 200, 3), i * 40, dtype=np.uint8))
    writer.release()

    manifest_path = build_test_manifest(
        video_path=video_path,
        mask_path=mask_path,
        out_dir=tmp_path / "dataset",
        num_frames=2,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["spots"]) == 2
    assert len(manifest["samples"]) == 2

    class _FakeYOLO:
        def __init__(self, **_kwargs):
            pass

        def predict(self, frame, spots):
            return [SpotPrediction(spot_id=s.spot_id, state="vacant", confidence=0.95, overlap_score=0.0) for s in spots]

    monkeypatch.setattr("models_training.evaluate.YOLOPredictor", _FakeYOLO)
    res = evaluate_manifest(
        manifest_path=manifest_path,
        model_path="yolov8n.pt",
        tracking_uri=tmp_path.joinpath("mlruns").as_uri(),
        register_on_pass=False,
    )
    assert res.total_spots_evaluated == 4
    assert res.run_id is not None
    assert json.loads(json.dumps(asdict(res)))["total_spots_evaluated"] == 4


def test_evaluation_gate_f1_threshold_r15(tmp_path: Path):
    y_true = ["occupied"] * 10 + ["vacant"] * 10
    y_pred_pass = ["occupied"] * 9 + ["vacant"] + ["vacant"] * 10
    res_pass = compute_classification_metrics(y_true, y_pred_pass, f1_gate=0.90)
    assert res_pass.passed_gate is True
    assert res_pass.f1_occupied >= 0.90

    y_pred_fail = ["occupied"] * 6 + ["vacant"] * 4 + ["vacant"] * 10
    res_fail = compute_classification_metrics(y_true, y_pred_fail, f1_gate=0.90)
    assert res_fail.passed_gate is False

    cm_img = save_confusion_matrix_plot(res_pass.confusion_matrix, tmp_path / "cm.png")
    assert cm_img.exists() and cm_img.stat().st_size > 0

    uri = tmp_path.joinpath("mlruns").as_uri()
    run_id = log_result_to_mlflow(
        result=res_pass,
        model_path="nonexistent_weights.pt",
        tracking_uri=uri,
        experiment_name="test-parking-eval",
        register_on_pass=False,
    )
    assert run_id is not None

    # Soft-deleting in UI shouldn't break subsequent runs
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name("test-parking-eval")
    assert exp is not None
    client.delete_experiment(exp.experiment_id)
    restored_run_id = log_result_to_mlflow(
        result=res_pass,
        model_path="nonexistent_weights.pt",
        tracking_uri=uri,
        experiment_name="test-parking-eval",
        register_on_pass=False,
    )
    assert restored_run_id is not None
