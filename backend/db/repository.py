from typing import Any

from sqlalchemy import desc, func, select, text
from sqlalchemy.orm import Session

from backend.api.schemas import SettingsUpdateRequest, SpotIn
from backend.db.models import AlertEvent, AlertRule, Observation, Parking, Spot

DEFAULT_PARKING_ID = 1


class ParkingRepository:
    """Data-access layer for parking config, spots, alert rules, and status queries."""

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

    def update_settings(
        self,
        payload: SettingsUpdateRequest,
        parking_id: int = DEFAULT_PARKING_ID,
    ) -> tuple[Parking, AlertRule]:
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

    def _fetch_latest_spot_rows(self, parking_id: int) -> list[dict[str, Any]]:
        """Fetch active spots and latest observation in 1 query (LATERAL on Postgres, window on SQLite)."""
        bind = self.db.get_bind()
        dialect = bind.dialect.name if bind is not None else ""
        if dialect == "postgresql":
            stmt = text(
                """
                SELECT s.spot_id, o.state, o.confidence, o.video_time_sec, o.observed_at
                FROM spots s
                LEFT JOIN LATERAL (
                    SELECT state, confidence, video_time_sec, observed_at
                    FROM observations
                    WHERE spot_pk = s.id
                    ORDER BY observed_at DESC, id DESC
                    LIMIT 1
                ) o ON true
                WHERE s.parking_id = :parking_id AND s.is_active = true
                ORDER BY s.spot_id ASC
                """
            )
            rows = self.db.execute(stmt, {"parking_id": parking_id}).all()
        else:
            ranked = (
                select(
                    Observation.spot_pk.label("spot_pk"),
                    Observation.state.label("state"),
                    Observation.confidence.label("confidence"),
                    Observation.video_time_sec.label("video_time_sec"),
                    Observation.observed_at.label("observed_at"),
                    func.row_number()
                    .over(
                        partition_by=Observation.spot_pk,
                        order_by=(desc(Observation.observed_at), desc(Observation.id)),
                    )
                    .label("rn"),
                )
                .subquery()
            )
            rows = self.db.execute(
                select(
                    Spot.spot_id,
                    ranked.c.state,
                    ranked.c.confidence,
                    ranked.c.video_time_sec,
                    ranked.c.observed_at,
                )
                .select_from(Spot)
                .outerjoin(ranked, (Spot.id == ranked.c.spot_pk) & (ranked.c.rn == 1))
                .where(Spot.parking_id == parking_id, Spot.is_active.is_(True))
                .order_by(Spot.spot_id.asc())
            ).all()

        return [
            {
                "spot_id": spot_id,
                "state": state or "unknown",
                "confidence": confidence,
                "video_time_sec": video_time_sec,
                "observed_at": observed_at.isoformat() if observed_at else None,
            }
            for spot_id, state, confidence, video_time_sec, observed_at in rows
        ]

    def get_live_status(self, parking_id: int = DEFAULT_PARKING_ID) -> dict[str, Any]:
        """Compute current occupancy snapshot directly from PostgreSQL (R3, R9)."""
        spot_entries = self._fetch_latest_spot_rows(parking_id)

        occupied = sum(1 for s in spot_entries if s["state"] == "occupied")
        vacant = sum(1 for s in spot_entries if s["state"] == "vacant")
        unknown = sum(1 for s in spot_entries if s["state"] == "unknown")
        total = len(spot_entries)

        # Never count unknown as vacant; rate is unavailable if any spot is unknown (R9)
        rate_available = total > 0 and unknown == 0
        occupancy_pct = round(100.0 * occupied / total, 1) if rate_available else None

        events = list(
            self.db.scalars(
                select(AlertEvent)
                .join(AlertRule, AlertEvent.rule_id == AlertRule.id)
                .where(AlertRule.parking_id == parking_id)
                .order_by(desc(AlertEvent.triggered_at), desc(AlertEvent.id))
                .limit(20)
            ).all()
        )
        alerts_out = [
            {
                "id": e.id,
                "occupancy_pct": e.occupancy_pct,
                "channel": e.channel,
                "status": e.status,
                "triggered_at": e.triggered_at.isoformat(),
            }
            for e in events
        ]

        return {
            "total_spots": total,
            "occupied": occupied,
            "vacant": vacant,
            "unknown": unknown,
            "rate_available": rate_available,
            "occupancy_pct": occupancy_pct,
            "spots": spot_entries,
            "alerts": alerts_out,
        }

