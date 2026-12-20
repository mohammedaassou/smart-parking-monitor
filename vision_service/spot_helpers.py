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


def spots_to_mask(spots: list[dict], width: int, height: int) -> np.ndarray:
    """Render white spot polygons onto a black mask image for portable dataset/backup export."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for item in spots:
        pts = np.array(item["polygon"], dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [pts], 255)
    return mask


def extract_spots_from_mask(mask_path: Path, min_size: int = 10) -> tuple[list[dict], int, int]:
    """Extract white connected regions from a binary mask PNG into sorted spot rectangles."""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask image: {mask_path}")

    h, w = mask.shape[:2]
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=4)

    boxes: list[tuple[int, int, int, int]] = []
    for label_id in range(1, num_labels):
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        if bw >= min_size and bh >= min_size:
            boxes.append((x, y, x + bw, y + bh))

    boxes.sort(key=lambda b: (b[1], b[0]))
    pad = max(2, len(str(len(boxes))))
    spots = [
        {
            "spot_id": f"P-{idx + 1:0{pad}d}",
            "polygon": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        }
        for idx, (x1, y1, x2, y2) in enumerate(boxes)
    ]
    return spots, w, h


def save_spots_locally(
    spots: list[dict],
    out_dir: Path,
    frame_width: int,
    frame_height: int,
) -> tuple[Path, Path]:
    """Write `spots.json` and `mask.png` locally so drawn zones survive restarts offline."""
    out_dir.mkdir(parents=True, exist_ok=True)
    spots_path = out_dir / "spots.json"
    mask_path = out_dir / "mask.png"

    spots_path.write_text(json.dumps({"spots": spots}, indent=2), encoding="utf-8")
    mask = spots_to_mask(spots, width=frame_width, height=frame_height)
    cv2.imwrite(str(mask_path), mask)
    return spots_path, mask_path


def summarize_occupancy(
    spots: Sequence[SpotZone],
    states: Mapping[str, str],
) -> tuple[int, int, int, int, float | None]:
    """Return `(total, occupied, vacant, unknown, occupancy_pct)` without counting unknown as vacant (R9)."""
    counts = Counter(states.get(s.spot_id, "unknown") for s in spots)
    occupied = counts["occupied"]
    vacant = counts["vacant"]
    total = len(spots)
    unknown = total - occupied - vacant
    rate = round(100.0 * occupied / total, 1) if total > 0 and unknown == 0 else None
    return total, occupied, vacant, unknown, rate


def read_spots_json(spots_path: Path) -> tuple[list[dict], int | None, int | None]:
    """Load `{spot_id, polygon}` entries and optional frame dimensions from a spots JSON file."""
    raw = json.loads(spots_path.read_text(encoding="utf-8"))
    items = raw["spots"] if isinstance(raw, dict) and "spots" in raw else raw
    spots = [{"spot_id": s["spot_id"], "polygon": s["polygon"]} for s in items]
    width = raw.get("frame_width") if isinstance(raw, dict) else None
    height = raw.get("frame_height") if isinstance(raw, dict) else None
    return spots, width, height


def push_spots_to_backend(
    spots: list[dict],
    backend_url: str,
    username: str = "",
    password: str = "",
    http_client: httpx.Client | None = None,
    token: str | None = None,
) -> bool:
    """Authenticate with FastAPI (or reuse `token`) and sync spots into PostgreSQL via PUT /api/spots."""
    base = backend_url.rstrip("/")
    own_client = http_client is None
    client = http_client or httpx.Client(timeout=5.0)
    try:
        auth_token = token
        if not auth_token:
            login_resp = client.post(
                f"{base}/auth/login",
                json={"username": username, "password": password},
            )
            if login_resp.status_code != 200:
                logger.warning("Backend auth failed (%s): %s", login_resp.status_code, login_resp.text)
                return False
            auth_token = login_resp.json()["access_token"]

        put_resp = client.put(
            f"{base}/api/spots",
            json={"spots": spots},
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        if put_resp.status_code != 200:
            logger.warning("PUT /api/spots failed (%s): %s", put_resp.status_code, put_resp.text)
            return False
        return True
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        logger.warning("Backend unreachable at %s (%s); saved locally only", base, exc)
        return False
    finally:
        if own_client:
            client.close()


def load_spot_zones(
    backend_url: str,
    fallback_dir: Path | None = None,
    http_client: httpx.Client | None = None,
) -> list[SpotZone]:
    """Fetch active spot zones from backend API, falling back to local spots.json if needed."""
    base = backend_url.rstrip("/")
    own_client = http_client is None
    client = http_client or httpx.Client(timeout=5.0)
    try:
        resp = client.get(f"{base}/api/spots", timeout=5.0)
        resp.raise_for_status()
        items = resp.json()
        if isinstance(items, list) and items:
            return [SpotZone(spot_id=s["spot_id"], polygon=s["polygon"]) for s in items]
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        logger.warning("Failed to load spots from %s/api/spots (%s); trying local fallback", base, exc)
    finally:
        if own_client:
            client.close()

    if fallback_dir is not None:
        local_spots = fallback_dir / "spots.json"
        if local_spots.is_file():
            items, _, _ = read_spots_json(local_spots)
            return [SpotZone(spot_id=s["spot_id"], polygon=s["polygon"]) for s in items]
    return []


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
    spots_path, mask_path = save_spots_locally(spots, out_dir, frame_width, frame_height)
    synced = False
    if auto_push and backend_url:
        synced = push_spots_to_backend(spots, backend_url, username, password, token=token)
    return spots_path, mask_path, synced


def main() -> int:
    """Headless CLI entrypoint to import an existing mask PNG into spots.json + PostgreSQL."""
    cfg = get_vision_settings()
    parser = argparse.ArgumentParser(description="Import binary spot mask PNG & sync to PostgreSQL")
    parser.add_argument("--load-mask", required=True, help="Path to binary spot mask PNG")
    parser.add_argument("--out-dir", default="", help="Output folder (defaults to mask folder)")
    parser.add_argument("--backend", default=cfg.backend_api_url)
    parser.add_argument("--username", default=cfg.admin_username)
    parser.add_argument("--password", default=cfg.admin_password)
    parser.add_argument("--no-push", action="store_true", help="Save locally without calling backend API")
    args = parser.parse_args()

    mask_path = Path(args.load_mask)
    out_dir = Path(args.out_dir) if args.out_dir else mask_path.parent
    spots, w, h = extract_spots_from_mask(mask_path)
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
    print(f"Saved {len(spots)} spot(s) to {spots_path} & {saved_mask} (PostgreSQL synced={synced})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
