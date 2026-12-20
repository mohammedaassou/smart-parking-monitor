"""Spot-crop ParkingCNN classifier implementing the shared SpotPredictor contract."""
from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from vision_service.predictors import (
    SpotPrediction,
    SpotZone,
    VehicleDetection,
    crop_spot_bgr,
)


# Définit le même réseau pour l’entraînement et le chargement des poids.
def build_parking_cnn():
    """Build the compact 2-class (`empty` vs `not_empty`) CNN shared by training and inference."""
    # Charge les couches PyTorch au moment où le CNN est demandé.
    from torch import nn

    # Applique les couches dans l’ordre indiqué aux vignettes des places.
    return nn.Sequential(
        # La première convolution passe des trois canaux couleur à seize cartes de caractéristiques.
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        # La fonction ReLU met les valeurs négatives à zéro.
        nn.ReLU(inplace=True),
        # Le max pooling réduit la hauteur et la largeur en gardant des réponses fortes.
        nn.MaxPool2d(2),
        # La deuxième convolution produit trente-deux cartes de caractéristiques.
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        # Applique la même activation aux nouvelles cartes.
        nn.ReLU(inplace=True),
        # Réduit à nouveau la taille des cartes.
        nn.MaxPool2d(2),
        # La dernière convolution produit soixante-quatre cartes.
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        # Active les réponses avant leur regroupement.
        nn.ReLU(inplace=True),
        # Calcule une valeur moyenne par carte, quelle que soit sa taille spatiale.
        nn.AdaptiveAvgPool2d((1, 1)),
        # Transforme les cartes réduites en un vecteur par image.
        nn.Flatten(),
        # Transforme le vecteur en deux scores bruts, un par classe.
        nn.Linear(64, 2),
    )


def preprocess_crop_rgb(crop_bgr: np.ndarray, img_size: int) -> np.ndarray:
    """Convert a BGR spot crop to a resized CHW float32 array in `[0, 1]`."""
    # Passe de l’ordre des couleurs d’OpenCV à l’ordre RGB attendu à l’entraînement.
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    # Redimensionne la vignette à la taille carrée du modèle.
    resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    # Ramène les pixels entre zéro et un, puis place les canaux avant hauteur et largeur.
    return np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))


class CNNPredictor:
    """Classifies cropped spot patches directly (`empty` vs `not_empty`) behind SpotPredictor."""

    def __init__(self, model_path: str, occ_threshold: float = 0.5) -> None:
        """Load trained ParkingCNN checkpoint weights once for fast batched inference."""
        import torch

        # Mémorise le chemin des poids et le seuil de décision du CNN.
        self.model_path = model_path
        self.occ_threshold = occ_threshold
        # Le CNN classe des vignettes, donc cette liste de boîtes reste vide.
        self.last_detections: list[VehicleDetection] = []
        # Ce prédicteur exécute le réseau sur le processeur.
        self.device = torch.device("cpu")

        # Charge les poids et les paramètres sauvegardés pour cette architecture.
        ckpt = torch.load(model_path, map_location=self.device, weights_only=True)
        # Reprend la taille utilisée à l’entraînement, ou 64 si elle est absente du fichier.
        self.img_size = int(ckpt.get("img_size", 64))
        # Lit l’ordre des classes pour retrouver la bonne colonne de sortie.
        class_to_idx = ckpt.get("class_to_idx", {"empty": 0, "not_empty": 1})
        # Retient la colonne qui correspond à la classe occupée.
        self.occupied_idx = int(class_to_idx.get("not_empty", 1))

        # Reconstruit le réseau avant de lui transmettre les poids sauvegardés.
        self.model = build_parking_cnn().to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        # Place le réseau en mode évaluation avant la première prédiction.
        self.model.eval()

    def predict(self, frame: np.ndarray, spots: list[SpotZone]) -> list[SpotPrediction]:
        """Crop every configured spot polygon from `frame` and run one batched CNN pass."""
        import torch

        # Sans place configurée, aucune vignette ne doit être classée.
        if not spots:
            return []

        # Garde les vignettes valides et leurs indices dans la liste des places.
        batch_arrays: list[np.ndarray] = []
        valid_indices: list[int] = []
        # Prépare une vignette par place en conservant son indice d’origine.
        for idx, spot in enumerate(spots):
            crop = crop_spot_bgr(frame, spot.polygon)
            # Un contour hors image ou vide n’apporte aucune vignette à classer.
            if crop is None:
                continue
            # Convertit la vignette dans le format attendu à l’entraînement.
            batch_arrays.append(preprocess_crop_rgb(crop, self.img_size))
            # Associe la vignette à sa place pour retrouver son résultat après le calcul.
            valid_indices.append(idx)

        # Ce dictionnaire reliera chaque place traitée à son score.
        probs_by_idx: dict[int, float] = {}
        # Lance le réseau seulement si au moins une vignette est disponible.
        if batch_arrays:
            # Regroupe les vignettes dans un tenseur pour un seul passage du réseau.
            tensor = torch.from_numpy(np.stack(batch_arrays)).to(self.device)
            # En prédiction, PyTorch peut éviter de mémoriser les calculs utilisés pour l’entraînement.
            with torch.no_grad():
                # Le CNN renvoie deux scores bruts par vignette.
                logits = self.model(tensor)
                # Softmax convertit les scores en probabilités. Garde celle de la classe occupée.
                probs = torch.softmax(logits, dim=1)[:, self.occupied_idx].tolist()
            # Rattache chaque score à l’indice de la place dans la liste.
            probs_by_idx = dict(zip(valid_indices, probs))

        predictions: list[SpotPrediction] = []
        # Prépare une prédiction pour chaque place configurée.
        for idx, spot in enumerate(spots):
            # Le code prend zéro quand aucune vignette n’a été classée pour cette place.
            prob_occ = float(probs_by_idx.get(idx, 0.0))
            # Le seuil sépare les deux états à partir de la probabilité d’occupation.
            state: Literal["occupied", "vacant"] = (
                "occupied" if prob_occ >= self.occ_threshold else "vacant"
            )
            # Garde la probabilité de l’état choisi.
            conf = prob_occ if state == "occupied" else 1.0 - prob_occ
            # Prépare un résultat dans le même format que le prédicteur YOLO.
            predictions.append(
                SpotPrediction(
                    spot_id=spot.spot_id,
                    state=state,
                    confidence=round(conf, 4),
                    # Le champ commun overlap_score porte ici la probabilité d’occupation.
                    overlap_score=round(prob_occ, 4),
                )
            )
        # Renvoie les résultats dans l’ordre des places reçues.
        return predictions
