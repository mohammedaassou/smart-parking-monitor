"""Train the lightweight ParkingCNN classifier on `empty/` and `not_empty/` spot crops."""
import argparse
import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder

from models_training.evaluate import compute_classification_metrics
from vision_service.cnn_predictor import build_parking_cnn

# Fixe les indices de classes pour que l’entraînement et la prédiction parlent le même langage.
CLASS_TO_IDX: dict[str, int] = {"empty": 0, "not_empty": 1}


class SpotFolder(ImageFolder):
    """Restrict `ImageFolder` to `empty/` (`0`) and `not_empty/` (`1`), ignoring sibling `frames/`."""

    # Autorise seulement les deux dossiers de classes. Le dossier frames ne représente pas une classe.
    def find_classes(self, directory: str | Path) -> tuple[list[str], dict[str, int]]:
        # Vérifie que les dossiers attendus existent avant de lire les images.
        missing = [name for name in CLASS_TO_IDX if not (Path(directory) / name).is_dir()]
        if missing:
            raise FileNotFoundError(f"Expected class folder(s) {missing} under {directory}")
        # Renvoie les noms dans le même ordre que les indices de classes.
        return list(CLASS_TO_IDX), dict(CLASS_TO_IDX)


# Résume les poids sauvegardés, les tailles des jeux et les meilleurs scores.
@dataclass(frozen=True, slots=True)
class TrainSummary:
    weights_path: str
    epochs: int
    img_size: int
    train_samples: int
    val_samples: int
    best_val_f1: float
    best_val_acc: float


# Entraîne le CNN sur des vignettes déjà étiquetées et conserve les meilleurs poids.
def train_cnn(
    data_dir: Path,
    out_path: Path,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-3,
    img_size: int = 64,
    seed: int = 42,
    val_ratio: float = 0.2,
) -> TrainSummary:
    """Train ParkingCNN via `torchvision.datasets.ImageFolder` and save best weights."""
    # Fixe la graine des tirages PyTorch pour rendre les essais plus comparables.
    torch.manual_seed(seed)

    # Redimensionne les vignettes, puis les transforme en tenseurs avec des valeurs entre zéro et un.
    transform = transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor()])
    # ImageFolder associe chaque vignette à l’indice de son dossier de classe.
    dataset = SpotFolder(root=str(data_dir), transform=transform)

    # Le découpage en deux jeux est tenté à partir de deux images.
    if len(dataset) > 1:
        # Compte les exemples de chaque classe avant de choisir le mode de découpage.
        counts = Counter(dataset.targets)
        n_classes = len(counts)
        # Calcule combien d’images seront réservées à la validation.
        n_val = math.ceil(len(dataset) * val_ratio)
        # Vérifie que chaque classe peut être représentée dans les deux jeux.
        can_stratify = min(counts.values()) >= 2 and n_val >= n_classes and (len(dataset) - n_val) >= n_classes
        # Ce découpage sélectionne des indices d’images. Il ne regroupe pas les images par vidéo.
        train_idx, val_idx = train_test_split(
            range(len(dataset)),
            test_size=val_ratio,
            # Essaie de préserver la proportion des classes quand les effectifs le permettent.
            stratify=dataset.targets if can_stratify else None,
            # Utilise une graine fixe pour reproduire le même découpage.
            random_state=seed,
        )
    # Avec une seule image, garde la vignette pour l’entraînement sans jeu de validation.
    else:
        train_idx, val_idx = list(range(len(dataset))), []

    # Crée deux vues du même dataset sans recopier les images.
    train_ds = Subset(dataset, train_idx)
    val_ds = Subset(dataset, val_idx)
    # Garde les tailles pour le bilan final et le calcul de la perte moyenne.
    train_size, val_size = len(train_ds), len(val_ds)

    # Charge des lots d’images et mélange leur ordre pendant l’entraînement.
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    # La validation lit ses lots dans l’ordre fixé par le découpage.
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Utilise CUDA si disponible, sinon MPS sur Mac, sinon le processeur.
    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    # Crée le réseau et le place sur le même appareil que les données.
    model = build_parking_cnn().to(device)
    # AdamW ajuste les poids à partir des gradients calculés pendant l’entraînement.
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    # La perte compare les deux scores du réseau avec la classe attendue.
    criterion = nn.CrossEntropyLoss()

    # Récupère l’indice de la classe occupée pour traduire les prédictions.
    occ_idx = dataset.class_to_idx["not_empty"]
    # Prépare le dossier de destination des poids.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Une première mesure valide peut dépasser la valeur initiale de F1.
    best_f1 = -1.0
    best_acc = 0.0

    # Une époque correspond à un passage sur les lots d’entraînement.
    for epoch in range(1, epochs + 1):
        # Place le réseau en mode entraînement.
        model.train()
        # Repart de zéro pour la perte cumulée de cette époque.
        total_loss = 0.0
        # Chaque lot fournit les images et leurs classes attendues.
        for x_batch, y_batch in train_loader:
            # Déplace les images et les classes sur l’appareil utilisé par le modèle.
            x_dev, y_dev = x_batch.to(device), y_batch.to(device)
            # Efface les gradients du lot précédent avant le prochain calcul.
            optimizer.zero_grad()
            # Calcule les scores du lot et mesure leur écart aux classes attendues.
            loss = criterion(model(x_dev), y_dev)
            # Calcule l’effet de la perte sur chaque paramètre du réseau.
            loss.backward()
            # Applique la mise à jour aux poids du CNN.
            optimizer.step()
            # Pondère la perte moyenne du lot par son nombre d’images avant de l’ajouter.
            total_loss += float(loss.item()) * len(y_batch)

        # Passe en mode évaluation pour mesurer la qualité sans ajuster les poids.
        model.eval()
        # Prépare les listes des classes attendues et prédites.
        y_true: list[str] = []
        y_pred: list[str] = []
        # Désactive le calcul des gradients pendant la validation.
        with torch.no_grad():
            # Passe chaque lot de validation dans le CNN.
            for x_batch, y_batch in val_loader:
                # argmax prend l’indice du plus grand score pour chaque image.
                preds = model(x_batch.to(device)).argmax(dim=1).cpu().tolist()
                # Convertit les indices de sortie en états occupé ou libre.
                y_pred.extend("occupied" if p == occ_idx else "vacant" for p in preds)
                # Convertit les indices attendus dans le même vocabulaire avant la comparaison.
                y_true.extend("occupied" if t == occ_idx else "vacant" for t in y_batch.tolist())

        # Mesure le F1 de la classe occupée à partir des états attendus et prédits.
        metrics = compute_classification_metrics(y_true, y_pred)
        # Calcule séparément la proportion de prédictions correctes.
        val_acc = round(float(accuracy_score(y_true, y_pred)), 4) if y_true else 0.0
        val_f1 = metrics.f1_occupied
        # Divise la perte cumulée par le nombre d’images d’entraînement.
        train_loss = total_loss / max(1, train_size)
        # Affiche les mesures de cette époque dans le terminal.
        print(f"[Epoch {epoch}/{epochs}] train_loss={train_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}")

        # Enregistre les poids si le F1 égale ou dépasse le meilleur résultat obtenu.
        if val_f1 >= best_f1:
            best_f1 = val_f1
            best_acc = val_acc
            # Copie les poids sur le processeur pour faciliter leur chargement plus tard.
            cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            # Sauvegarde aussi la taille d’image et l’ordre des classes dont la prédiction aura besoin.
            torch.save(
                {
                    "arch": "parking_cnn",
                    "img_size": img_size,
                    "class_to_idx": dataset.class_to_idx,
                    "state_dict": cpu_state,
                },
                out_path,
            )

    # Renvoie le chemin des poids et un résumé des mesures d’entraînement.
    return TrainSummary(
        weights_path=str(out_path),
        epochs=epochs,
        img_size=img_size,
        train_samples=train_size,
        val_samples=val_size,
        best_val_f1=max(0.0, best_f1),
        best_val_acc=best_acc,
    )


# Déclare les paramètres qu’on peut régler depuis le terminal.
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ParkingCNN training."""
    parser = argparse.ArgumentParser(description="Train ParkingCNN on empty/ and not_empty/ spot crops")
    # Attend un dossier qui contient empty et not_empty.
    parser.add_argument("--data-dir", default="models_training/dataset", help="Directory containing empty/ and not_empty/")
    # Indique où sauvegarder le fichier de poids du CNN.
    parser.add_argument("--out", default="models_training/artifacts/parking_cnn_best.pt", help="Output .pt weights file")
    # Règle le nombre de passages, la taille des lots, le pas d’apprentissage et la taille des images.
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for training ParkingCNN."""
    # Transforme les options du terminal en arguments de train_cnn.
    args = parse_args(argv)
    summary = train_cnn(
        data_dir=Path(args.data_dir),
        out_path=Path(args.out),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        img_size=args.img_size,
        seed=args.seed,
    )
    # Convertit le résumé de l’entraînement en JSON lisible.
    print(json.dumps(asdict(summary), indent=2))
    return 0


# Permet de lancer le script comme module Python.
if __name__ == "__main__":
    raise SystemExit(main())
