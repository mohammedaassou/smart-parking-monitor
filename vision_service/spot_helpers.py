"""Headless parking spot mask/JSON persistence and PostgreSQL sync helpers (R1)."""
import argparse
import json
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import httpx
import numpy as np

from vision_service.config import get_vision_settings
from vision_service.predictors import SpotZone

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# Convertit les contours des places en une image qui montre leurs surfaces.
def spots_to_mask(spots: list[dict], width: int, height: int) -> np.ndarray:
    """Render white spot polygons onto a black mask image for portable dataset/backup export."""
    # Crée un fond noir de la même hauteur et largeur que l’image source.
    mask = np.zeros((height, width), dtype=np.uint8)
    # Ajoute une zone blanche par place configurée.
    for item in spots:
        # Convertit les sommets en pixels entiers pour OpenCV.
        pts = np.array(item["polygon"], dtype=np.int32).reshape((-1, 1, 2))
        # Remplit la zone blanche à l’intérieur du contour.
        cv2.fillPoly(mask, [pts], 255)
    # Renvoie le masque au code qui va l’écrire sur disque.
    return mask


# Transforme les régions blanches d’un masque en rectangles de places.
def extract_spots_from_mask(mask_path: Path, min_size: int = 10) -> tuple[list[dict], int, int]:
    """Extract white connected regions from a binary mask PNG into sorted spot rectangles."""
    # Lit une seule valeur de gris par pixel pour isoler le blanc.
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    # Une image absente ou illisible ne peut pas être convertie en contours.
    if mask is None:
        raise FileNotFoundError(f"Could not read mask image: {mask_path}")

    # Garde la hauteur et la largeur du masque pour les renvoyer avec les places.
    h, w = mask.shape[:2]
    # Convertit les pixels en noir ou blanc en utilisant un seuil de 127.
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    # Regroupe les pixels blancs voisins par leurs côtés et mesure chaque région.
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=4)

    # Accumule le rectangle englobant de chaque région de taille suffisante.
    boxes: list[tuple[int, int, int, int]] = []
    # Le label zéro correspond au fond noir et reste en dehors de la liste.
    for label_id in range(1, num_labels):
        # Lit le coin supérieur gauche de la zone, puis sa largeur et sa hauteur.
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        # Écarte les petites régions qui ne ressemblent pas aux places attendues.
        if bw >= min_size and bh >= min_size:
            # Déduit le coin inférieur droit à partir de la largeur et de la hauteur.
            boxes.append((x, y, x + bw, y + bh))

    # Le tri du haut vers le bas puis de gauche à droite stabilise la numérotation.
    boxes.sort(key=lambda b: (b[1], b[0]))
    # Prévoit au moins deux chiffres, comme dans P-01.
    pad = max(2, len(str(len(boxes))))
    # Fabrique les identifiants et les quatre coins des rectangles.
    spots = [
        {
            "spot_id": f"P-{idx + 1:0{pad}d}",
            "polygon": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        }
        for idx, (x1, y1, x2, y2) in enumerate(boxes)
    ]
    # Renvoie les contours et la taille du masque pour les appels suivants.
    return spots, w, h


# Sauvegarde les places dans deux formats pour retrouver le même cadrage.
def save_spots_locally(
    spots: list[dict],
    out_dir: Path,
    frame_width: int,
    frame_height: int,
) -> tuple[Path, Path]:
    """Write `spots.json` and `mask.png` locally so drawn zones survive restarts offline."""
    # Crée le dossier de sortie s’il n’existe pas encore.
    out_dir.mkdir(parents=True, exist_ok=True)
    # Le JSON conserve le nom de chaque place. Le PNG conserve leurs surfaces.
    spots_path = out_dir / "spots.json"
    mask_path = out_dir / "mask.png"

    # Écrit les identifiants et les coordonnées dans le JSON.
    spots_path.write_text(json.dumps({"spots": spots}, indent=2), encoding="utf-8")
    # Génère le masque aux dimensions de l’image d’origine.
    mask = spots_to_mask(spots, width=frame_width, height=frame_height)
    # Enregistre le masque en PNG.
    cv2.imwrite(str(mask_path), mask)
    # Renvoie les deux chemins au code qui a demandé la sauvegarde.
    return spots_path, mask_path


# Fait le bilan des places pour le bandeau d’occupation.
def summarize_occupancy(
    spots: Sequence[SpotZone],
    states: Mapping[str, str],
) -> tuple[int, int, int, int, float | None]:
    """Return `(total, occupied, vacant, unknown, occupancy_pct)` without counting unknown as vacant (R9)."""
    # Une place sans état enregistré est comptée comme inconnue.
    counts = Counter(states.get(s.spot_id, "unknown") for s in spots)
    # Récupère les nombres de places occupées et libres à partir des états.
    occupied = counts["occupied"]
    vacant = counts["vacant"]
    # Compte les places configurées, y compris celles dont l’état est inconnu.
    total = len(spots)
    # Le reste correspond aux places dont on ne connaît pas l’état.
    unknown = total - occupied - vacant
    # Le taux est disponible quand il y a des places et que tous les états sont connus.
    rate = round(100.0 * occupied / total, 1) if total > 0 and unknown == 0 else None
    # Renvoie les compteurs et le taux dans l’ordre attendu par l’interface.
    return total, occupied, vacant, unknown, rate


# Lit un fichier local de contours et ses dimensions si elles sont présentes.
def read_spots_json(spots_path: Path) -> tuple[list[dict], int | None, int | None]:
    """Load `{spot_id, polygon}` entries and optional frame dimensions from a spots JSON file."""
    # Convertit le texte JSON du fichier en objets Python.
    raw = json.loads(spots_path.read_text(encoding="utf-8"))
    # Accepte une liste directe ou un objet qui contient la clé spots.
    items = raw["spots"] if isinstance(raw, dict) and "spots" in raw else raw
    # Isole les deux champs que le prédicteur utilise pour chaque place.
    spots = [{"spot_id": s["spot_id"], "polygon": s["polygon"]} for s in items]
    # Récupère les dimensions du cadre si le JSON les renseigne.
    width = raw.get("frame_width") if isinstance(raw, dict) else None
    height = raw.get("frame_height") if isinstance(raw, dict) else None
    # Renvoie les contours et les dimensions éventuelles.
    return spots, width, height


# Envoie la liste des places au backend en utilisant un jeton d’accès.
def push_spots_to_backend(
    spots: list[dict],
    backend_url: str,
    username: str = "",
    password: str = "",
    http_client: httpx.Client | None = None,
    token: str | None = None,
) -> bool:
    """Authenticate with FastAPI (or reuse `token`) and sync spots into PostgreSQL via PUT /api/spots."""
    # Évite une double barre oblique en ajoutant ensuite le chemin de l’API.
    base = backend_url.rstrip("/")
    # Mémorise qui a créé le client HTTP pour savoir qui devra le fermer.
    own_client = http_client is None
    # Réutilise un client fourni par l’appelant ou applique un délai d’attente de cinq secondes.
    client = http_client or httpx.Client(timeout=5.0)
    try:
        # Reprend le jeton existant pour éviter une connexion inutile.
        auth_token = token
        # Demande un jeton au backend seulement si aucun n’a été fourni.
        if not auth_token:
            # Envoie les identifiants à la route qui délivre le jeton.
            login_resp = client.post(
                f"{base}/auth/login",
                json={"username": username, "password": password},
            )
            # En cas de refus de connexion, la synchronisation ne peut pas continuer.
            if login_resp.status_code != 200:
                logger.warning("Backend auth failed (%s): %s", login_resp.status_code, login_resp.text)
                return False
            # Extrait le jeton de la réponse JSON du backend.
            auth_token = login_resp.json()["access_token"]

        # Envoie la liste complète des contours et le jeton d’accès à la route de mise à jour.
        put_resp = client.put(
            f"{base}/api/spots",
            json={"spots": spots},
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        # Un autre statut que 200 indique que la mise à jour n’a pas été confirmée.
        if put_resp.status_code != 200:
            logger.warning("PUT /api/spots failed (%s): %s", put_resp.status_code, put_resp.text)
            return False
        # La réponse 200 confirme la synchronisation.
        return True
    # Signale les erreurs réseau et les réponses qui ne contiennent pas les champs attendus.
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        logger.warning("Backend unreachable at %s (%s); saved locally only", base, exc)
        return False
    # Ne ferme que le client que cette fonction a créé.
    finally:
        if own_client:
            client.close()


def load_local_spots(fallback_dir: Path) -> list[dict]:
    """Load `{spot_id, polygon}` dicts from local `spots.json` or `mask.png` if present."""
    local_spots = fallback_dir / "spots.json"
    if local_spots.is_file():
        items, _, _ = read_spots_json(local_spots)
        return items
    local_mask = fallback_dir / "mask.png"
    if local_mask.is_file():
        items, _, _ = extract_spots_from_mask(local_mask)
        return items
    return []


# Cherche les contours côté backend ou dans le dossier de secours.
def load_spot_zones(
    backend_url: str,
    fallback_dir: Path | None = None,
    http_client: httpx.Client | None = None,
    *,
    token: str | None = None,
    username: str = "",
    password: str = "",
    sync_if_empty: bool = False,
) -> list[SpotZone]:
    """Fetch active spot zones from backend API, falling back to local files and optionally seeding an empty DB."""
    # Normalise l’adresse avant d’ajouter /api/spots.
    base = backend_url.rstrip("/")
    # Si l’appelant fournit un client, il reste responsable de sa fermeture.
    own_client = http_client is None
    client = http_client or httpx.Client(timeout=5.0)
    backend_empty = False
    # Essaie le backend avant de se tourner vers le fichier local.
    try:
        try:
            # Demande la liste des places actives.
            resp = client.get(f"{base}/api/spots", timeout=5.0)
            # Convertit les réponses HTTP en erreur si la demande a échoué.
            resp.raise_for_status()
            # Décode la réponse JSON en objets Python.
            items = resp.json()
            # Convertit une liste non vide en objets SpotZone utilisés par le prédicteur.
            if isinstance(items, list):
                if items:
                    return [SpotZone(spot_id=s["spot_id"], polygon=s["polygon"]) for s in items]
                backend_empty = True
        # Une erreur de lecture de la réponse déclenche la recherche locale.
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            logger.warning("Failed to load spots from %s/api/spots (%s); trying local fallback", base, exc)

        # La solution locale dépend du dossier de secours fourni par l’appelant.
        if fallback_dir is not None:
            local_items = load_local_spots(fallback_dir)
            if local_items and backend_empty and sync_if_empty and (token or (username and password)):
                synced = push_spots_to_backend(
                    local_items,
                    backend_url,
                    username=username,
                    password=password,
                    http_client=client,
                    token=token,
                )
                logger.info(
                    "Seeded %d local spot(s) from %s into empty backend (synced=%s)",
                    len(local_items),
                    fallback_dir,
                    synced,
                )
            return [SpotZone(spot_id=s["spot_id"], polygon=s["polygon"]) for s in local_items]
        # Une liste vide indique qu’aucune des sources n’a fourni de place.
        return []
    # Ferme le client créé ici même si la réponse est déjà disponible.
    finally:
        if own_client:
            client.close()


# Sauvegarde les fichiers locaux puis peut transmettre les contours au backend.
def persist_spots(
    spots: list[dict],
    out_dir: Path,
    frame_width: int,
    frame_height: int,
    backend_url: str | None = None,
    username: str = "admin",
    password: str = "change_me_admin_pass",
    auto_push: bool = True,
    token: str | None = None,
) -> tuple[Path, Path, bool]:
    """Auto-save `spots.json` + `mask.png` locally and optionally sync to PostgreSQL."""
    # Écrit les fichiers avant tout appel réseau pour les garder disponibles hors ligne.
    spots_path, mask_path = save_spots_locally(spots, out_dir, frame_width, frame_height)
    # Sans demande réseau réussie, la synchronisation reste à False.
    synced = False
    # Envoie les contours seulement si la synchronisation est activée et qu’une adresse existe.
    if auto_push and backend_url:
        synced = push_spots_to_backend(spots, backend_url, username, password, token=token)
    # Renvoie les chemins locaux et le résultat de la synchronisation.
    return spots_path, mask_path, synced


# Point d’entrée pour importer un masque depuis le terminal.
def main() -> int:
    """Headless CLI entrypoint to import an existing mask PNG into spots.json + PostgreSQL."""
    # Réutilise les réglages du service comme valeurs par défaut.
    cfg = get_vision_settings()
    # Prépare la commande qui recevra le chemin du masque et le dossier de sortie.
    parser = argparse.ArgumentParser(description="Import binary spot mask PNG & sync to PostgreSQL")
    # Le chemin du masque est le seul argument obligatoire.
    parser.add_argument("--load-mask", required=True, help="Path to binary spot mask PNG")
    # Sans dossier de sortie explicite, la commande utilise le dossier du masque.
    parser.add_argument("--out-dir", default="", help="Output folder (defaults to mask folder)")
    # Permet de remplacer l’adresse et les identifiants du backend pour cette commande.
    parser.add_argument("--backend", default=cfg.backend_api_url)
    parser.add_argument("--username", default=cfg.admin_username)
    parser.add_argument("--password", default=cfg.admin_password)
    # Permet de sauvegarder les fichiers sans envoyer les contours au backend.
    parser.add_argument("--no-push", action="store_true", help="Save locally without calling backend API")
    # Lit et vérifie les arguments saisis dans le terminal.
    args = parser.parse_args()

    # Convertit le texte en chemin et choisit le dossier de sortie.
    mask_path = Path(args.load_mask)
    out_dir = Path(args.out_dir) if args.out_dir else mask_path.parent
    # Récupère les places du masque et les dimensions à réutiliser pour la sauvegarde.
    spots, w, h = extract_spots_from_mask(mask_path)
    # Sauvegarde le résultat et demande la synchronisation sauf si --no-push est utilisé.
    spots_path, saved_mask, synced = persist_spots(
        spots=spots,
        out_dir=out_dir,
        frame_width=w,
        frame_height=h,
        backend_url=args.backend,
        username=args.username,
        password=args.password,
        auto_push=not args.no_push,
    )
    # Affiche le nombre de places, les fichiers produits et l’état de la synchronisation.
    print(f"Saved {len(spots)} spot(s) to {spots_path} & {saved_mask} (PostgreSQL synced={synced})")
    # Renvoie zéro pour indiquer que la commande s’est terminée.
    return 0


# Permet de lancer cette fonction avec python -m vision_service.spot_helpers.
if __name__ == "__main__":
    raise SystemExit(main())
