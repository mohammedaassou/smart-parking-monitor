"""Unit tests for YOLO manifest generation, F1 evaluation gate, and MLflow tracking."""
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from models_training.build_dataset import build_dataset, export_spot_crops
from models_training.evaluate import (
    compute_classification_metrics,
    evaluate_manifest,
    log_result_to_mlflow,
    save_confusion_matrix_plot,
)
from models_training.train import train_cnn
from vision_service.cnn_predictor import CNNPredictor
from vision_service.predictors import SpotPrediction, SpotZone


def test_export_spot_crops_creates_empty_and_not_empty_folders(tmp_path: Path):
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    spots = [
        SpotZone(spot_id="P-01", polygon=[[10, 20], [60, 20], [60, 80], [10, 80]]),
        SpotZone(spot_id="P-02", polygon=[[100, 20], [150, 20], [150, 80], [100, 80]]),
    ]
    counts = export_spot_crops(
        frame=frame,
        spots=spots,
        states={"P-01": "vacant", "P-02": "occupied"},
        out_dir=tmp_path,
        prefix="sample_000000",
    )
    assert counts == {"vacant": 1, "occupied": 1}
    assert (tmp_path / "empty" / "sample_000000_P-01.jpg").is_file()
    assert (tmp_path / "not_empty" / "sample_000000_P-02.jpg").is_file()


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

    manifest_path = build_dataset(
        video_path=video_path,
        mask_path=mask_path,
        out_dir=tmp_path / "dataset",
        num_frames=2,
        export_crops=True,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["spots"]) == 2
    assert len(manifest["samples"]) == 2
    assert (tmp_path / "dataset" / "empty").is_dir()
    assert not list((tmp_path / "dataset" / "frames").glob("review_*.jpg"))

    class _PrelabelYOLO:
        def __init__(self, **_kwargs):
            pass

        def predict(self, frame, spots):
            return [
                SpotPrediction(
                    spot_id=s.spot_id,
                    state="occupied" if idx == 0 else "vacant",
                    confidence=0.9,
                    overlap_score=0.6 if idx == 0 else 0.0,
                )
                for idx, s in enumerate(spots)
            ]

    monkeypatch.setattr("models_training.build_dataset.YOLOPredictor", _PrelabelYOLO)
    pre_manifest = build_dataset(
        video_path=video_path,
        mask_path=mask_path,
        out_dir=tmp_path / "dataset_pre",
        num_frames=2,
        export_crops=True,
        prelabel_model="yolov8n-obb.pt",
    )
    pre_data = json.loads(pre_manifest.read_text(encoding="utf-8"))
    assert pre_data["samples"][0]["labels"] == {"P-01": "occupied", "P-02": "vacant"}
    assert len(list((tmp_path / "dataset_pre" / "not_empty").glob("*.jpg"))) == 2
    assert len(list((tmp_path / "dataset_pre" / "empty").glob("*.jpg"))) == 2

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


def test_train_cnn_and_evaluate_with_cnn_predictor(tmp_path: Path):
    # Create distinct synthetic crops (dark=empty, bright=not_empty) + matching full test frame
    data_dir = tmp_path / "cnn_dataset"
    (data_dir / "empty").mkdir(parents=True)
    (data_dir / "not_empty").mkdir(parents=True)
    (data_dir / "frames").mkdir(parents=True)

    for idx in range(8):
        cv2.imwrite(str(data_dir / "empty" / f"e_{idx}.jpg"), np.full((32, 32, 3), 15, dtype=np.uint8))
        cv2.imwrite(str(data_dir / "not_empty" / f"o_{idx}.jpg"), np.full((32, 32, 3), 240, dtype=np.uint8))

    weights_path = tmp_path / "parking_cnn_best.pt"
    summary = train_cnn(
        data_dir=data_dir,
        out_path=weights_path,
        epochs=12,
        batch_size=4,
        lr=1e-2,
        img_size=32,
        seed=42,
    )
    assert weights_path.is_file()
    assert summary.best_val_f1 >= 0.90

    frame = np.full((100, 200, 3), 15, dtype=np.uint8)
    frame[20:80, 100:150] = 240
    cv2.imwrite(str(data_dir / "frames" / "frame_000000.jpg"), frame)

    manifest_path = data_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "spots": [
                    {"spot_id": "P-01", "polygon": [[10, 20], [60, 20], [60, 80], [10, 80]]},
                    {"spot_id": "P-02", "polygon": [[100, 20], [150, 20], [150, 80], [100, 80]]},
                ],
                "samples": [
                    {
                        "image_path": "frames/frame_000000.jpg",
                        "labels": {"P-01": "vacant", "P-02": "occupied"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    predictor = CNNPredictor(str(weights_path))
    assert predictor.predict(frame, []) == []

    mlflow_uri = tmp_path.joinpath("mlruns").as_uri()
    res = evaluate_manifest(
        manifest_path=manifest_path,
        model_path=str(weights_path),
        predictor_type="cnn",
        tracking_uri=mlflow_uri,
        model_name="parking-models",
        register_on_pass=True,
        model_tag="synthetic-cnn-v1",
    )
    assert res.f1_occupied >= 0.90
    assert res.passed_gate is True
    assert res.run_id is not None

    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=mlflow_uri)
    mv = client.get_model_version_by_alias("parking-models", "champion")
    assert mv.tags["predictor_type"] == "cnn"
    assert mv.tags["model_family"] == "ParkingCNN"
    assert mv.tags["model_file"] == "parking_cnn_best.pt"
    assert mv.tags["label"] == "synthetic-cnn-v1"
    assert "ParkingCNN (parking_cnn_best.pt)" in (mv.description or "")

    # Subsequent YOLO registration without explicit --champion must preserve CNN as @champion
    yolo_weights = tmp_path / "yolov8n_dummy.pt"
    yolo_weights.write_bytes(b"dummy-yolo")
    res_yolo = compute_classification_metrics(
        ["occupied", "vacant"],
        ["occupied", "vacant"],
        f1_gate=0.80,
    )
    from models_training.evaluate import log_result_to_mlflow as _log_res

    _log_res(
        result=res_yolo,
        model_path=str(yolo_weights),
        predictor_type="yolo",
        tracking_uri=mlflow_uri,
        model_name="parking-models",
        register_on_pass=True,
        model_tag="yolo-after-cnn",
    )
    assert client.get_model_version_by_alias("parking-models", "champion").tags["predictor_type"] == "cnn"

    # Explicit promote_champion=True can still promote another model when desired
    _log_res(
        result=res_yolo,
        model_path=str(yolo_weights),
        predictor_type="yolo",
        tracking_uri=mlflow_uri,
        model_name="parking-models",
        register_on_pass=True,
        promote_champion=True,
        model_tag="yolo-explicit-champ",
    )
    assert client.get_model_version_by_alias("parking-models", "champion").tags["predictor_type"] == "yolo"
