from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models import AlertRule, Parking, Spot
from backend.schemas import SettingsUpdateRequest, SpotIn


DEFAULT_PARKING_ID = 1


class ParkingRepository:
    """Data-access layer for parking config, spots, and alert rules."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def ensure_defaults(self) -> Parking:
        parking = self.db.get(Parking, DEFAULT_PARKING_ID)
        if parking is None:
            parking = Parking(
                id=DEFAULT_PARKING_ID,
                name="Parking Principal",
                source_type="mp4",
                source_uri="/data/videos/sample.mp4",
            )
            self.db.add(parking)
            self.db.flush()

        rule = self.db.scalar(select(AlertRule).where(AlertRule.parking_id == parking.id))
        if rule is None:
            self.db.add(
                AlertRule(
                    parking_id=parking.id,
                    threshold_pct=90,
                    hold_seconds=10,
                    reactivation_pct=80,
                    recipient_email="manager@example.com",
                    is_armed=True,
                )
            )
        self.db.commit()
        return parking

    def list_active_spots(self, parking_id: int = DEFAULT_PARKING_ID) -> list[Spot]:
        stmt = (
            select(Spot)
            .where(Spot.parking_id == parking_id, Spot.is_active.is_(True))
            .order_by(Spot.spot_id.asc())
        )
        return list(self.db.scalars(stmt).all())

    def replace_spots(self, spots: list[SpotIn], parking_id: int = DEFAULT_PARKING_ID) -> list[Spot]:
        """Persist spot definitions for a parking, keeping unique spot_ids (R1)."""
        existing_rows = list(self.db.scalars(select(Spot).where(Spot.parking_id == parking_id)).all())
        by_id = {row.spot_id: row for row in existing_rows}
        incoming_ids = {item.spot_id for item in spots}

        for row in existing_rows:
            if row.spot_id not in incoming_ids:
                row.is_active = False

        for item in spots:
            if item.spot_id in by_id:
                row = by_id[item.spot_id]
                row.polygon_json = item.polygon
                row.is_active = True
            else:
                self.db.add(
                    Spot(
                        parking_id=parking_id,
                        spot_id=item.spot_id,
                        polygon_json=item.polygon,
                        is_active=True,
                    )
                )

        self.db.commit()
        return self.list_active_spots(parking_id)

    def get_settings(self, parking_id: int = DEFAULT_PARKING_ID) -> tuple[Parking, AlertRule]:
        parking = self.db.get(Parking, parking_id)
        rule = self.db.scalar(select(AlertRule).where(AlertRule.parking_id == parking_id))
        if parking is None or rule is None:
            parking = self.ensure_defaults()
            rule = self.db.scalar(select(AlertRule).where(AlertRule.parking_id == parking.id))
        assert rule is not None
        return parking, rule

    def update_settings(self, payload: SettingsUpdateRequest, parking_id: int = DEFAULT_PARKING_ID) -> tuple[Parking, AlertRule]:
        parking, rule = self.get_settings(parking_id)
        parking.name = payload.parking_name.strip()
        parking.source_type = payload.source_type
        parking.source_uri = payload.source_uri.strip()

        rule.threshold_pct = payload.threshold_pct
        rule.hold_seconds = payload.hold_seconds
        rule.reactivation_pct = payload.reactivation_pct
        rule.recipient_email = payload.recipient_email.strip()

        self.db.commit()
        self.db.refresh(parking)
        self.db.refresh(rule)
        return parking, rule
