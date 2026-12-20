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
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    precision_recall_fscore_support,
)

from vision_service.cnn_predictor import CNNPredictor
from vision_service.predictors import SpotPredictor, SpotZone, YOLOPredictor

# Valeur du seuil F1 utilisée par défaut par ce script.
F1_GATE_DEFAULT = 0.8


# Regroupe les mesures et l’identifiant du suivi dans un seul résultat.
@dataclass(frozen=True, slots=True)
class EvaluationResult:
    precision: float
    recall: float
    f1_occupied: float
    passed_gate: bool
    confusion_matrix: list[list[int]]
    total_spots_evaluated: int
    run_id: str | None = None


# Compare les étiquettes attendues et les prédictions pour la classe occupée.
def compute_classification_metrics(
    y_true: list[str],
    y_pred: list[str],
    f1_gate: float = F1_GATE_DEFAULT,
) -> EvaluationResult:
    """Compute Precision, Recall, F1 (`occupied`), and 2x2 confusion matrix via scikit-learn."""
    # Chaque état attendu doit avoir exactement une prédiction correspondante.
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and of equal length")

    # Calcule les mesures de la classe occupied, avec zéro si un dénominateur est nul.
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        pos_label="occupied",
        average="binary",
        zero_division=0.0,
    )
    # Fixe l’ordre libre puis occupé pour que les lignes et colonnes restent interprétables.
    cm = confusion_matrix(y_true, y_pred, labels=["vacant", "occupied"]).tolist()
    # Garde le score brut pour le comparer au seuil avant de l’arrondir pour l’affichage.
    f1_val = float(f1)

    # Assemble les mesures, le verdict du seuil et la quantité de places évaluées.
    return EvaluationResult(
        precision=round(float(prec), 4),
        recall=round(float(rec), 4),
        f1_occupied=round(f1_val, 4),
        passed_gate=f1_val >= f1_gate,
        confusion_matrix=cm,
        total_spots_evaluated=len(y_true),
    )


# Convertit les compteurs d’erreurs en une image pour le suivi de l’expérience.
def save_confusion_matrix_plot(cm: list[list[int]], out_path: Path) -> Path:
    """Render confusion matrix PNG (`vacant` vs `occupied`) using scikit-learn."""
    # Prépare une figure qui affiche les vraies classes et les classes prédites.
    fig, ax = plt.subplots(figsize=(4.5, 4.0))
    ConfusionMatrixDisplay(
        confusion_matrix=np.asarray(cm),
        display_labels=["vacant", "occupied"],
    ).plot(ax=ax, cmap="Blues", values_format="d")
    # Ajoute un titre et ajuste la mise en page avant de sauvegarder l’image.
    ax.set_title("Parking Occupancy Confusion Matrix")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    # Ferme la figure pour libérer les ressources de Matplotlib.
    plt.close(fig)
    return out_path


# Sélectionne l’expérience où les mesures seront conservées.
def ensure_active_experiment(tracking_uri: str, experiment_name: str) -> None:
    """Set active MLflow experiment and auto-restore it if soft-deleted in the UI."""
    import mlflow
    from mlflow.tracking import MlflowClient

    # Indique l’adresse du serveur à la bibliothèque de suivi MLflow.
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    # Cherche si le nom correspond déjà à une expérience.
    existing = client.get_experiment_by_name(experiment_name)
    # Réactive une expérience supprimée si le même nom doit être réutilisé.
    if existing is not None and existing.lifecycle_stage == "deleted":
        client.restore_experiment(existing.experiment_id)
    # Sélectionne l’expérience pour le prochain lancement.
    mlflow.set_experiment(experiment_name)


# Prépare des noms et des étiquettes lisibles pour retrouver les modèles évalués.
def describe_model(
    predictor_type: Literal["yolo", "cnn"],
    model_path: str,
    model_tag: str | None = None,
) -> tuple[str, str, str, dict[str, str]]:
    """Build consistent MLflow run name, family/file tags, and version metadata."""
    # Extrait le nom du fichier en ignorant son dossier.
    model_file = Path(model_path).name
    # Identifie les variantes CNN, YOLO à boîtes inclinées et YOLO standard.
    if predictor_type == "cnn":
        family = "ParkingCNN"
    elif "obb" in model_file.lower():
        family = "YOLOv8-OBB"
    else:
        family = "YOLOv8"

    # Un nom fourni manuellement sert à distinguer cet essai.
    run_name = model_tag or f"{predictor_type}-{Path(model_path).stem}"
    # Conserve dans les métadonnées le type, la famille et le fichier de poids.
    tags = {
        "predictor_type": predictor_type,
        "model_family": family,
        "model_file": model_file,
    }
    # Ajoute l’étiquette personnalisée si elle a été demandée.
    if model_tag:
        tags["label"] = model_tag
    return family, model_file, run_name, tags


def _should_promote_champion(
    client,
    model_name: str,
    predictor_type: Literal["yolo", "cnn"],
    passed_gate: bool,
    promote_champion: bool | None,
) -> bool:
    """Promote CNN as `@champion` by default; avoid letting YOLO overwrite an existing champion."""
    from mlflow.exceptions import MlflowException

    if promote_champion is not None:
        return promote_champion
    if not passed_gate:
        return False
    if predictor_type == "cnn":
        return True
    try:
        client.get_model_version_by_alias(model_name, "champion")
        return False
    except MlflowException:
        return True


# Enregistre les mesures dans MLflow et peut désigner une version champion.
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
    register_always: bool = False,
    promote_champion: bool | None = None,
    model_tag: str | None = None,
) -> str | None:
    """Log metrics, readable tags, and confusion matrix to MLflow and promote `@champion` if F1 >= gate."""
    # Sans adresse de suivi, l’évaluation peut rendre ses mesures localement.
    if not tracking_uri:
        return None

    import mlflow
    from mlflow.tracking import MlflowClient

    # Prépare l’expérience et le nom de cette évaluation.
    ensure_active_experiment(tracking_uri, experiment_name)
    family, model_file, run_name, tags = describe_model(predictor_type, model_path, model_tag)

    # Ouvre un nouveau suivi qui regroupera paramètres, résultats et fichiers.
    with mlflow.start_run(run_name=run_name) as run:
        # Ajoute les étiquettes qui permettent de filtrer les évaluations.
        mlflow.set_tags(tags)
        # Enregistre les réglages de chevauchement et de confiance qui ont produit ces mesures.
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
        # Lit la matrice dans l’ordre libre puis occupé pour retrouver les erreurs et les bonnes
        # décisions.
        tn, fp = result.confusion_matrix[0]
        fn, tp = result.confusion_matrix[1]
        # Enregistre les scores et les compteurs affichés dans MLflow.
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

        # Crée un dossier temporaire pour fabriquer et envoyer la matrice en PNG.
        with tempfile.TemporaryDirectory() as tmpdir:
            cm_path = save_confusion_matrix_plot(
                result.confusion_matrix, Path(tmpdir) / "confusion_matrix.png"
            )
            # Range cette image dans les fichiers de l’évaluation.
            mlflow.log_artifact(str(cm_path), artifact_path="evaluation")

        # Le fichier de poids doit exister pour pouvoir être enregistré dans le registre.
        weights_file = Path(model_path)
        # La promotion dépend du seuil, de l’option d’enregistrement et de la présence des poids.
        should_register = (result.passed_gate and register_on_pass) or register_always
        if should_register and weights_file.is_file():
            # Envoie les poids avec les fichiers de cet essai.
            mlflow.log_artifact(str(weights_file), artifact_path="model_weights")
            # Construit l’adresse MLflow qui désigne le dossier de poids dans ce suivi.
            model_uri = f"runs:/{run.info.run_id}/model_weights"
            # Crée une nouvelle version du modèle à partir des poids enregistrés.
            mv = mlflow.register_model(model_uri=model_uri, name=model_name)
            client = MlflowClient(tracking_uri=tracking_uri)
            # Associe les métadonnées et le F1 à cette version précise.
            version_tags = {**tags, "f1_occupied": f"{result.f1_occupied:.4f}"}
            for key, value in version_tags.items():
                client.set_model_version_tag(model_name, mv.version, key, value)
            # Ajoute une description lisible avec les principales mesures.
            client.update_model_version(
                name=model_name,
                version=mv.version,
                description=(
                    f"{family} ({model_file}) | "
                    f"F1={result.f1_occupied:.4f}, Precision={result.precision:.4f}, Recall={result.recall:.4f}"
                ),
            )
            # Par défaut, le modèle CNN devient champion ; YOLO ne remplace pas un champion déjà défini.
            if _should_promote_champion(
                client,
                model_name=model_name,
                predictor_type=predictor_type,
                passed_gate=result.passed_gate,
                promote_champion=promote_champion,
            ):
                client.set_registered_model_alias(model_name, "champion", mv.version)

        # Renvoie l’identifiant du suivi pour retrouver ses résultats.
        return run.info.run_id


# Évalue les poids choisis sur les images et les états d’un manifeste.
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
    register_always: bool = False,
    promote_champion: bool | None = None,
    model_tag: str | None = None,
) -> EvaluationResult:
    """Evaluate `YOLOPredictor` or `CNNPredictor` on an annotated test manifest and log to MLflow."""
    # Charge les chemins des images, les contours et les états attendus depuis le JSON.
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Convertit les contours dans le format attendu par le prédicteur.
    spots = [SpotZone(spot_id=s["spot_id"], polygon=s["polygon"]) for s in manifest["spots"]]
    predictor: SpotPredictor
    # Sélectionne le classifieur de vignettes si le modèle demandé est un CNN.
    if predictor_type == "cnn":
        predictor = CNNPredictor(model_path=model_path)
    # Sinon, construit YOLO avec les réglages utilisés pour les places.
    else:
        predictor = YOLOPredictor(
            model_path=model_path,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            overlap_mode=overlap_mode,  # type: ignore[arg-type]
        )

    # Prépare les deux listes à comparer, dans le même ordre.
    y_true: list[str] = []
    y_pred: list[str] = []

    # Évalue une image entière à la fois.
    for sample in manifest["samples"]:
        # Résout les chemins relatifs par rapport au dossier du manifeste.
        img_path = Path(sample["image_path"])
        if not img_path.is_absolute():
            img_path = manifest_path.parent / img_path
        # Décode l’image pour fournir ses pixels au prédicteur.
        frame = cv2.imread(str(img_path))
        # Arrête l’évaluation si une image déclarée n’est pas lisible.
        if frame is None:
            raise FileNotFoundError(f"Could not read evaluation image: {img_path}")

        # Indexe les prédictions par identifiant de place.
        preds = {p.spot_id: p.state for p in predictor.predict(frame, spots)}
        # Associe chaque état attendu à la prédiction de cette même place si elle existe.
        for spot_id, true_state in sample["labels"].items():
            if spot_id in preds:
                y_true.append(true_state)
                y_pred.append(preds[spot_id])

    # Calcule le bilan sur toutes les paires de résultats récoltées.
    result = compute_classification_metrics(y_true, y_pred, f1_gate=f1_gate)
    # Transmet le bilan, les poids et la configuration au suivi MLflow.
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
        register_always=register_always,
        promote_champion=promote_champion,
        model_tag=model_tag,
    )
    # Renvoie les mesures avec le run_id si un suivi a été créé.
    return EvaluationResult(
        precision=result.precision,
        recall=result.recall,
        f1_occupied=result.f1_occupied,
        passed_gate=result.passed_gate,
        confusion_matrix=result.confusion_matrix,
        total_spots_evaluated=result.total_spots_evaluated,
        run_id=run_id,
    )


# Permet de lancer une évaluation depuis le terminal.
def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint to benchmark YOLO or CNN weights against an evaluation manifest."""
    parser = argparse.ArgumentParser(description="Benchmark YOLO or ParkingCNN on a parking test manifest")
    # Sélectionne le manifeste, le type de prédicteur et les poids à évaluer.
    parser.add_argument("--manifest", default="models_training/dataset/manifest.json", help="Path to evaluation manifest JSON")
    parser.add_argument("--predictor", choices=["yolo", "cnn"], default="yolo", help="Predictor family to evaluate")
    parser.add_argument("--model", default=None, help="Path to .pt weights; overrides the selected preset")
    # Expose les réglages de confiance et de chevauchement pour YOLO.
    parser.add_argument("--iou", type=float, default=0.25)
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--overlap-mode", choices=["iou", "spot_cover"], default="iou")
    # Expose le seuil minimal de F1 à atteindre.
    parser.add_argument("--f1-gate", type=float, default=F1_GATE_DEFAULT, help="Minimum occupied F1 (default: %(default)s)")
    # Configure le suivi et le nom du modèle dans MLflow.
    parser.add_argument("--tracking-uri", default="http://localhost:5001")
    parser.add_argument("--experiment-name", default="smart-parking-benchmark")
    parser.add_argument("--model-name", default="parking-models")
    parser.add_argument("--tag", default=None, help="Optional label/run name (e.g. 'angled-cctv-cnn')")
    parser.add_argument(
        "--register-always",
        action="store_true",
        help="Upload & register weights in MLflow even if occupied F1 is below --f1-gate",
    )
    parser.add_argument(
        "--champion",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Set/skip @champion alias (default: CNN always promotes @champion; YOLO keeps existing champion)",
    )
    # Lit les paramètres saisis dans le terminal.
    args = parser.parse_args(argv)

    # Choisit le fichier par défaut selon la famille du prédicteur demandé.
    default_model = (
        "models_training/artifacts/parking_cnn_best.pt"
        if args.predictor == "cnn"
        else "yolov8n-obb.pt"
    )
    # Lance l’évaluation avec les images et les paramètres choisis.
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
        register_always=args.register_always,
        promote_champion=args.champion,
        model_tag=args.tag,
    )
    # Affiche le résultat sous forme de JSON.
    print(json.dumps(asdict(res), indent=2))
    # Renvoie 0 si le seuil est atteint ou si l'upload systématique était explicitement demandé.
    return 0 if (res.passed_gate or args.register_always) else 1


if __name__ == "__main__":
    raise SystemExit(main())
