from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.api.schemas import (
    SettingsOut,
    SettingsUpdateRequest,
    SpotOut,
    SpotsUpdateRequest,
)
from backend.db.models import AdminUser
from backend.db.repository import ParkingRepository
from backend.db.session import get_db
from backend.services.security import require_admin

router = APIRouter(prefix="/api", tags=["config"])


def _to_spot_list(spots: list) -> list[SpotOut]:
    return [SpotOut(id=s.id, spot_id=s.spot_id, polygon=s.polygon_json, is_active=s.is_active) for s in spots]


def _to_settings_out(parking, rule) -> SettingsOut:
    return SettingsOut(
        parking_name=parking.name,
        source_type=parking.source_type,  # type: ignore[arg-type]
        source_uri=parking.source_uri,
        threshold_pct=rule.threshold_pct,
        hold_seconds=rule.hold_seconds,
        reactivation_pct=rule.reactivation_pct,
        recipient_email=rule.recipient_email,
    )


@router.get("/spots", response_model=list[SpotOut])
def get_spots(db: Annotated[Session, Depends(get_db)]) -> list[SpotOut]:
    """List active configured parking spots (public read for vision-service and Grafana)."""
    return _to_spot_list(ParkingRepository(db).list_active_spots())


@router.put("/spots", response_model=list[SpotOut])
def update_spots(
    payload: SpotsUpdateRequest,
    db: Annotated[Session, Depends(get_db)],
    _: Annotated[AdminUser, Depends(require_admin)],
) -> list[SpotOut]:
    """Replace active spot zones; rejects duplicates and requires admin auth (R1, R14)."""
    try:
        saved = ParkingRepository(db).replace_spots(payload.spots)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return _to_spot_list(saved)


@router.get("/settings", response_model=SettingsOut)
def get_settings_route(
    db: Annotated[Session, Depends(get_db)],
    _: Annotated[AdminUser, Depends(require_admin)],
) -> SettingsOut:
    """Retrieve video source and alert rule settings (Admin only, R14)."""
    parking, rule = ParkingRepository(db).get_settings()
    return _to_settings_out(parking, rule)


@router.put("/settings", response_model=SettingsOut)
def update_settings_route(
    payload: SettingsUpdateRequest,
    db: Annotated[Session, Depends(get_db)],
    _: Annotated[AdminUser, Depends(require_admin)],
) -> SettingsOut:
    """Update video source and alert thresholds (Admin only, R5, R11, R14)."""
    parking, rule = ParkingRepository(db).update_settings(payload)
    return _to_settings_out(parking, rule)
