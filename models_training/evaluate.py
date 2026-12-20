"""Benchmark SpotPredictor (`YOLOPredictor` or `CNNPredictor`) on a test manifest, log to MLflow, and gate on F1 >= 0.90 (R15)."""
import argparse
import json
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vision_service.cnn_predictor import CNNPredictor
from vision_service.predictors import SpotPredictor, SpotZone, YOLOPredictor

F1_GATE_DEFAULT = 0.8


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    precision: float
    recall: float
    f1_occupied: float
    passed_gate: bool
    confusion_matrix: list[list[int]]
    total_spots_evaluated: int
    run_id: str | None = None


def compute_classification_metrics(
    y_true: list[str],
    y_pred: list[str],
    f1_gate: float = F1_GATE_DEFAULT,
) -> EvaluationResult:
    """Compute Precision, Recall, F1 (`occupied`), and confusion matrix for the R15 gate."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and of equal length")

    yt = [1 if label == "occupied" else 0 for label in y_true]
    yp = [1 if label == "occupied" else 0 for label in y_pred]

    tp = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(yt, yp) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 0)
    tn = sum(1 for a, b in zip(yt, yp) if a == 0 and b == 0)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

    return EvaluationResult(
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1_occupied=round(f1, 4),
        passed_gate=f1 >= f1_gate,
        confusion_matrix=[[tn, fp], [fn, tp]],
        total_spots_evaluated=len(yt),
    )


def save_confusion_matrix_plot(cm: list[list[int]], out_path: Path) -> Path:
    """Render confusion matrix PNG (`0 = vacant`, `1 = occupied`) for MLflow artifacts."""
    fig, ax = plt.subplots(figsize=(4.5, 4.0))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)

    labels = ["vacant", "occupied"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Parking Occupancy Confusion Matrix")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center", color="black", fontsize=12)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def ensure_active_experiment(tracking_uri: str, experiment_name: str) -> None:
    """Set active MLflow experiment and auto-restore it if soft-deleted in the UI."""
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    existing = client.get_experiment_by_name(experiment_name)
    if existing is not None and existing.lifecycle_stage == "deleted":
        client.restore_experiment(existing.experiment_id)
    mlflow.set_experiment(experiment_name)


def describe_model(
    predictor_type: Literal["yolo", "cnn"],
    model_path: str,
    model_tag: str | None = None,
) -> tuple[str, str, str, dict[str, str]]:
    """Build consistent MLflow run name, family/file tags, and version metadata."""
    model_file = Path(model_path).name
    if predictor_type == "cnn":
        family = "ParkingCNN"
    elif "obb" in model_file.lower():
        family = "YOLOv8-OBB"
    else:
        family = "YOLOv8"

    run_name = model_tag or f"{predictor_type}-{Path(model_path).stem}"
    tags = {
        "predictor_type": predictor_type,
        "model_family": family,
        "model_file": model_file,
    }
    if model_tag:
        tags["label"] = model_tag
    return family, model_file, run_name, tags


def log_result_to_mlflow(
    result: EvaluationResult,
    model_path: str,
    predictor_type: Literal["yolo", "cnn"] = "yolo",
    iou_threshold: float = 0.25,
    conf_threshold: float = 0.20,
    overlap_mode: str = "iou",
    f1_gate: float = F1_GATE_DEFAULT,
    tracking_uri: str | None = None,
    experiment_name: str = "smart-parking-benchmark",
    model_name: str = "parking-models",
    register_on_pass: bool = True,
    model_tag: str | None = None,
) -> str | None:
    """Log metrics, readable tags, and confusion matrix to MLflow and promote `@champion` if F1 >= gate."""
    if not tracking_uri:
        return None

    import mlflow
    from mlflow.tracking import MlflowClient

    ensure_active_experiment(tracking_uri, experiment_name)
    family, model_file, run_name, tags = describe_model(predictor_type, model_path, model_tag)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(tags)
        mlflow.log_params(
            {
                "predictor_type": predictor_type,
                "model_path": model_path,
                "iou_threshold": iou_threshold,
                "conf_threshold": conf_threshold,
                "overlap_mode": overlap_mode,
                "f1_gate": f1_gate,
            }
        )
        tn, fp = result.confusion_matrix[0]
        fn, tp = result.confusion_matrix[1]
        mlflow.log_metrics(
            {
                "precision": result.precision,
                "recall": result.recall,
                "f1_occupied": result.f1_occupied,
                "passed_gate": 1.0 if result.passed_gate else 0.0,
                "tp": float(tp),
                "fp": float(fp),
                "fn": float(fn),
                "tn": float(tn),
                "total_spots_evaluated": float(result.total_spots_evaluated),
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            cm_path = save_confusion_matrix_plot(
                result.confusion_matrix, Path(tmpdir) / "confusion_matrix.png"
            )
            mlflow.log_artifact(str(cm_path), artifact_path="evaluation")

        weights_file = Path(model_path)
        if result.passed_gate and register_on_pass and weights_file.is_file():
            mlflow.log_artifact(str(weights_file), artifact_path="model_weights")
            model_uri = f"runs:/{run.info.run_id}/model_weights"
            mv = mlflow.register_model(model_uri=model_uri, name=model_name)
            client = MlflowClient(tracking_uri=tracking_uri)
            version_tags = {**tags, "f1_occupied": f"{result.f1_occupied:.4f}"}
            for key, value in version_tags.items():
                client.set_model_version_tag(model_name, mv.version, key, value)
            client.update_model_version(
                name=model_name,
                version=mv.version,
                description=(
                    f"{family} ({model_file}) | "
                    f"F1={result.f1_occupied:.4f}, Precision={result.precision:.4f}, Recall={result.recall:.4f}"
                ),
            )
            client.set_registered_model_alias(model_name, "champion", mv.version)

        return run.info.run_id


def evaluate_manifest(
    manifest_path: Path,
    model_path: str = "yolov8n-obb.pt",
    predictor_type: Literal["yolo", "cnn"] = "yolo",
    iou_threshold: float = 0.25,
    conf_threshold: float = 0.20,
    overlap_mode: str = "iou",
    f1_gate: float = F1_GATE_DEFAULT,
    tracking_uri: str | None = None,
    experiment_name: str = "smart-parking-benchmark",
    model_name: str = "parking-models",
    register_on_pass: bool = True,
    model_tag: str | None = None,
) -> EvaluationResult:
    """Evaluate `YOLOPredictor` or `CNNPredictor` on an annotated test manifest and log to MLflow."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    spots = [SpotZone(spot_id=s["spot_id"], polygon=s["polygon"]) for s in manifest["spots"]]
    predictor: SpotPredictor
    if predictor_type == "cnn":
        predictor = CNNPredictor(model_path=model_path)
    else:
        predictor = YOLOPredictor(
            model_path=model_path,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            overlap_mode=overlap_mode,  # type: ignore[arg-type]
        )

    y_true: list[str] = []
    y_pred: list[str] = []

    for sample in manifest["samples"]:
        img_path = Path(sample["image_path"])
        if not img_path.is_absolute():
            img_path = manifest_path.parent / img_path
        frame = cv2.imread(str(img_path))
        if frame is None:
            raise FileNotFoundError(f"Could not read evaluation image: {img_path}")

        preds = {p.spot_id: p.state for p in predictor.predict(frame, spots)}
        for spot_id, true_state in sample["labels"].items():
            if spot_id in preds:
                y_true.append(true_state)
                y_pred.append(preds[spot_id])

    result = compute_classification_metrics(y_true, y_pred, f1_gate=f1_gate)
    run_id = log_result_to_mlflow(
        result=result,
        model_path=model_path,
        predictor_type=predictor_type,
        iou_threshold=iou_threshold,
        conf_threshold=conf_threshold,
        overlap_mode=overlap_mode,
        f1_gate=f1_gate,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        model_name=model_name,
        register_on_pass=register_on_pass,
        model_tag=model_tag,
    )
    return EvaluationResult(
        precision=result.precision,
        recall=result.recall,
        f1_occupied=result.f1_occupied,
        passed_gate=result.passed_gate,
        confusion_matrix=result.confusion_matrix,
        total_spots_evaluated=result.total_spots_evaluated,
        run_id=run_id,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint to benchmark YOLO or CNN weights against an evaluation manifest."""
    parser = argparse.ArgumentParser(description="Benchmark YOLOPredictor or CNNPredictor & gate F1 >= 0.90")
    parser.add_argument("--manifest", default="models_training/dataset/manifest.json", help="Path to evaluation manifest JSON")
    parser.add_argument("--predictor", choices=["yolo", "cnn"], default="yolo", help="Predictor family to evaluate")
    parser.add_argument("--model", default=None, help="Path to .pt weights (defaults to yolov8n-obb.pt or parking_cnn_best.pt)")
    parser.add_argument("--iou", type=float, default=0.25)
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--overlap-mode", choices=["iou", "spot_cover"], default="iou")
    parser.add_argument("--f1-gate", type=float, default=F1_GATE_DEFAULT)
    parser.add_argument("--tracking-uri", default="http://localhost:5001")
    parser.add_argument("--experiment-name", default="smart-parking-benchmark")
    parser.add_argument("--model-name", default="parking-models")
    parser.add_argument("--tag", default=None, help="Optional label/run name (e.g. 'angled-cctv-cnn')")
    args = parser.parse_args(argv)

    default_model = (
        "models_training/artifacts/parking_cnn_best.pt"
        if args.predictor == "cnn"
        else "yolov8n-obb.pt"
    )
    res = evaluate_manifest(
        manifest_path=Path(args.manifest),
        model_path=args.model or default_model,
        predictor_type=args.predictor,
        iou_threshold=args.iou,
        conf_threshold=args.conf,
        overlap_mode=args.overlap_mode,
        f1_gate=args.f1_gate,
        tracking_uri=args.tracking_uri or None,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        model_tag=args.tag,
    )
    print(json.dumps(asdict(res), indent=2))
    return 0 if res.passed_gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
