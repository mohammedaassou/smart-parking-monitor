from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.db.models import Observation, Spot
from backend.db.repository import ParkingRepository
from backend.db.session import get_db

router = APIRouter(prefix="/api", tags=["status"])


@router.get("/status")
def get_live_status(db: Annotated[Session, Depends(get_db)]) -> dict:
    """Return current occupancy counts, percentage, per-spot states, and alerts from DB (R3, R9)."""
    data = ParkingRepository(db).get_live_status()
    data["grafana_url"] = get_settings().grafana_url
    return data


@router.get("/history")
def get_history(
    db: Annotated[Session, Depends(get_db)],
    start: str = Query(..., description="ISO-8601 start datetime"),
    end: str = Query(..., description="ISO-8601 end datetime"),
) -> dict:
    """Query occupancy observations over a validated period (R7)."""
    try:
        start_dt = datetime.fromisoformat(start.replace("Z", "+00:00"))
        end_dt = datetime.fromisoformat(end.replace("Z", "+00:00"))
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid date format; expected ISO-8601",
        ) from exc

    if start_dt >= end_dt:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid period: 'start' must be strictly earlier than 'end'",
        )

    stmt = (
        select(Observation, Spot.spot_id)
        .join(Spot, Observation.spot_pk == Spot.id)
        .where(Observation.observed_at >= start_dt, Observation.observed_at <= end_dt)
        .order_by(Observation.observed_at.asc())
        .limit(2000)
    )
    rows = db.execute(stmt).all()
    items = [
        {
            "spot_id": spot_id,
            "state": obs.state,
            "confidence": obs.confidence,
            "video_time_sec": obs.video_time_sec,
            "observed_at": obs.observed_at.isoformat(),
            "processed_at": obs.processed_at.isoformat(),
        }
        for obs, spot_id in rows
    ]
    return {"start": start_dt.isoformat(), "end": end_dt.isoformat(), "count": len(items), "items": items}
