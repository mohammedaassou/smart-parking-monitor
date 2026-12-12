"""Evaluate YOLO + IoU against an independent test manifest and gate on F1 >= 0.90 (R15)."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vision_service.detector import SpotZone, YOLODetector, ZoneIoUMatcher

F1_GATE_DEFAULT = 0.90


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
    """Compute Precision, Recall, F1 (for 'occupied'), and Confusion Matrix."""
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
    cm = [[tn, fp], [fn, tp]]

    return EvaluationResult(
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1_occupied=round(f1, 4),
        passed_gate=f1 >= f1_gate,
        confusion_matrix=cm,
        total_spots_evaluated=len(yt),
    )


def save_confusion_matrix_plot(cm: list[list[int]], out_path: Path) -> Path:
    """Render confusion matrix PNG (0=vacant, 1=occupied)."""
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


def evaluate_manifest(
    manifest_path: Path,
    model_path: str = "yolov8n.pt",
    iou_threshold: float = 0.25,
    conf_threshold: float = 0.25,
    overlap_mode: str = "iou",
    f1_gate: float = F1_GATE_DEFAULT,
    tracking_uri: str | None = None,
    experiment_name: str = "smart-parking-yolo",
    model_name: str = "parking-yolo",
    register_on_pass: bool = True,
) -> EvaluationResult:
    """Run YOLO + IoU on an independent test manifest and optionally log to MLflow."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    spots = [SpotZone(spot_id=s["spot_id"], polygon=s["polygon"]) for s in manifest["spots"]]

    detector = YOLODetector(model_path=model_path, conf_threshold=conf_threshold)
    matcher = ZoneIoUMatcher(iou_threshold=iou_threshold, overlap_mode=overlap_mode)  # type: ignore[arg-type]

    y_true: list[str] = []
    y_pred: list[str] = []

    for sample in manifest["samples"]:
        img_path = Path(sample["image_path"])
        if not img_path.is_absolute():
            img_path = manifest_path.parent / img_path
        frame = cv2.imread(str(img_path))
        if frame is None:
            raise FileNotFoundError(f"Could not read evaluation image: {img_path}")

        vehicles = detector.detect_vehicles(frame)
        preds = {p.spot_id: p.state for p in matcher.match(spots, vehicles)}
        for spot_id, true_state in sample["labels"].items():
            if spot_id in preds:
                y_true.append(true_state)
                y_pred.append(preds[spot_id])

    result = compute_classification_metrics(y_true, y_pred, f1_gate=f1_gate)
    run_id = log_result_to_mlflow(
        result=result,
        model_path=model_path,
        iou_threshold=iou_threshold,
        conf_threshold=conf_threshold,
        overlap_mode=overlap_mode,
        f1_gate=f1_gate,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        model_name=model_name,
        register_on_pass=register_on_pass,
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


def log_result_to_mlflow(
    result: EvaluationResult,
    model_path: str,
    iou_threshold: float,
    conf_threshold: float,
    overlap_mode: str,
    f1_gate: float,
    tracking_uri: str | None,
    experiment_name: str,
    model_name: str,
    register_on_pass: bool = True,
) -> str | None:
    """Log parameters, metrics, confusion matrix, and register @champion if gate passes."""
    if not tracking_uri:
        return None

    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run() as run:
        mlflow.log_params(
            {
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
            client.set_registered_model_alias(model_name, "champion", mv.version)

        return run.info.run_id


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate YOLO + IoU and gate on F1 >= 0.90")
    parser.add_argument("--manifest", required=True, help="Path to evaluation manifest JSON")
    parser.add_argument("--model", default="yolov8n.pt", help="Path to YOLO weights")
    parser.add_argument("--iou", type=float, default=0.25)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--overlap-mode", choices=["iou", "spot_cover"], default="iou")
    parser.add_argument("--f1-gate", type=float, default=F1_GATE_DEFAULT)
    parser.add_argument("--tracking-uri", default="http://localhost:5001")
    parser.add_argument("--model-name", default="parking-yolo")
    args = parser.parse_args()

    res = evaluate_manifest(
        manifest_path=Path(args.manifest),
        model_path=args.model,
        iou_threshold=args.iou,
        conf_threshold=args.conf,
        overlap_mode=args.overlap_mode,
        f1_gate=args.f1_gate,
        tracking_uri=args.tracking_uri,
        model_name=args.model_name,
    )
    print(json.dumps(res.__dict__, indent=2))
    return 0 if res.passed_gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
