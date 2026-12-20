"""Train the lightweight ParkingCNN classifier on `empty/` and `not_empty/` spot crops."""
import argparse
import json
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from vision_service.cnn_predictor import build_parking_cnn, preprocess_crop_rgb

CLASS_TO_IDX: dict[str, int] = {"empty": 0, "not_empty": 1}
IMAGE_SUFFIXES: set[str] = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True, slots=True)
class TrainSummary:
    weights_path: str
    epochs: int
    img_size: int
    train_samples: int
    val_samples: int
    best_val_f1: float
    best_val_acc: float


class SpotCropDataset(Dataset):
    """Loads cropped parking spot images from disk and preprocesses them for ParkingCNN."""

    def __init__(self, samples: list[tuple[Path, int]], img_size: int = 64) -> None:
        self.samples = samples
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Could not read spot image: {path}")
        tensor = torch.from_numpy(preprocess_crop_rgb(img, self.img_size))
        return tensor, label


def collect_labeled_crops(data_dir: Path, seed: int = 42, val_ratio: float = 0.2) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Scan `empty/` and `not_empty/` folders and create a stratified train/val split."""
    rng = random.Random(seed)
    train_items: list[tuple[Path, int]] = []
    val_items: list[tuple[Path, int]] = []

    for folder_name, label in CLASS_TO_IDX.items():
        folder = data_dir / folder_name
        if not folder.is_dir():
            raise FileNotFoundError(f"Expected class folder does not exist: {folder}")
        paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        if not paths:
            raise ValueError(f"No images found inside {folder}")
        rng.shuffle(paths)
        val_count = max(1, int(len(paths) * val_ratio)) if len(paths) > 1 else 0
        val_items.extend((p, label) for p in paths[:val_count])
        train_items.extend((p, label) for p in paths[val_count:])

    rng.shuffle(train_items)
    rng.shuffle(val_items)
    return train_items, val_items


def _binary_metrics(y_true: list[int], y_pred: list[int]) -> tuple[float, float]:
    """Return `(accuracy, f1_occupied)` for binary `{0: empty, 1: not_empty}` labels."""
    if not y_true:
        return 0.0, 0.0
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    return round(acc, 4), round(f1, 4)


def train_cnn(
    data_dir: Path,
    out_path: Path,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-3,
    img_size: int = 64,
    seed: int = 42,
) -> TrainSummary:
    """Train ParkingCNN on `empty/` and `not_empty/` and save best weights for evaluate.py."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_samples, val_samples = collect_labeled_crops(data_dir, seed=seed)
    train_loader = DataLoader(SpotCropDataset(train_samples, img_size), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(SpotCropDataset(val_samples, img_size), batch_size=batch_size, shuffle=False)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    model = build_parking_cnn().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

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
        y_true: list[int] = []
        y_pred: list[int] = []
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                preds = model(x_batch.to(device)).argmax(dim=1).cpu().tolist()
                y_pred.extend(preds)
                y_true.extend(y_batch.tolist())

        val_acc, val_f1 = _binary_metrics(y_true, y_pred)
        train_loss = total_loss / max(1, len(train_samples))
        print(f"[Epoch {epoch}/{epochs}] train_loss={train_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}")

        if val_f1 >= best_f1:
            best_f1 = val_f1
            best_acc = val_acc
            cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "arch": "parking_cnn",
                    "img_size": img_size,
                    "class_to_idx": CLASS_TO_IDX,
                    "state_dict": cpu_state,
                },
                out_path,
            )

    return TrainSummary(
        weights_path=str(out_path),
        epochs=epochs,
        img_size=img_size,
        train_samples=len(train_samples),
        val_samples=len(val_samples),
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
