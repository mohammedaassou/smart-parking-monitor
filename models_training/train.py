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

CLASS_TO_IDX: dict[str, int] = {"empty": 0, "not_empty": 1}


class SpotFolder(ImageFolder):
    """Restrict `ImageFolder` to `empty/` (`0`) and `not_empty/` (`1`), ignoring sibling `frames/`."""

    def find_classes(self, directory: str | Path) -> tuple[list[str], dict[str, int]]:
        missing = [name for name in CLASS_TO_IDX if not (Path(directory) / name).is_dir()]
        if missing:
            raise FileNotFoundError(f"Expected class folder(s) {missing} under {directory}")
        return list(CLASS_TO_IDX), dict(CLASS_TO_IDX)


@dataclass(frozen=True, slots=True)
class TrainSummary:
    weights_path: str
    epochs: int
    img_size: int
    train_samples: int
    val_samples: int
    best_val_f1: float
    best_val_acc: float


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
    torch.manual_seed(seed)

    transform = transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor()])
    dataset = SpotFolder(root=str(data_dir), transform=transform)

    if len(dataset) > 1:
        counts = Counter(dataset.targets)
        n_classes = len(counts)
        n_val = math.ceil(len(dataset) * val_ratio)
        can_stratify = min(counts.values()) >= 2 and n_val >= n_classes and (len(dataset) - n_val) >= n_classes
        train_idx, val_idx = train_test_split(
            range(len(dataset)),
            test_size=val_ratio,
            stratify=dataset.targets if can_stratify else None,
            random_state=seed,
        )
    else:
        train_idx, val_idx = list(range(len(dataset))), []

    train_ds = Subset(dataset, train_idx)
    val_ds = Subset(dataset, val_idx)
    train_size, val_size = len(train_ds), len(val_ds)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    model = build_parking_cnn().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    occ_idx = dataset.class_to_idx["not_empty"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_dev, y_dev = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x_dev), y_dev)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(y_batch)

        model.eval()
        y_true: list[str] = []
        y_pred: list[str] = []
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                preds = model(x_batch.to(device)).argmax(dim=1).cpu().tolist()
                y_pred.extend("occupied" if p == occ_idx else "vacant" for p in preds)
                y_true.extend("occupied" if t == occ_idx else "vacant" for t in y_batch.tolist())

        metrics = compute_classification_metrics(y_true, y_pred)
        val_acc = round(float(accuracy_score(y_true, y_pred)), 4) if y_true else 0.0
        val_f1 = metrics.f1_occupied
        train_loss = total_loss / max(1, train_size)
        print(f"[Epoch {epoch}/{epochs}] train_loss={train_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}")

        if val_f1 >= best_f1:
            best_f1 = val_f1
            best_acc = val_acc
            cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "arch": "parking_cnn",
                    "img_size": img_size,
                    "class_to_idx": dataset.class_to_idx,
                    "state_dict": cpu_state,
                },
                out_path,
            )

    return TrainSummary(
        weights_path=str(out_path),
        epochs=epochs,
        img_size=img_size,
        train_samples=train_size,
        val_samples=val_size,
        best_val_f1=max(0.0, best_f1),
        best_val_acc=best_acc,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ParkingCNN training."""
    parser = argparse.ArgumentParser(description="Train ParkingCNN on empty/ and not_empty/ spot crops")
    parser.add_argument("--data-dir", default="models_training/dataset", help="Directory containing empty/ and not_empty/")
    parser.add_argument("--out", default="models_training/artifacts/parking_cnn_best.pt", help="Output .pt weights file")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for training ParkingCNN."""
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
    print(json.dumps(asdict(summary), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
