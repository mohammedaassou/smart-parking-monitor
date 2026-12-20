import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.db.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


BigIntType = BigInteger().with_variant(Integer, "sqlite")
JsonType = JSON().with_variant(JSONB, "postgresql")


class Parking(Base):
    __tablename__ = "parkings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    source_type: Mapped[str] = mapped_column(String(20), nullable=False, default="mp4")
    source_uri: Mapped[str] = mapped_column(Text, nullable=False, default="/data/videos/sample.mp4")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    spots: Mapped[list["Spot"]] = relationship(back_populates="parking", cascade="all, delete-orphan")
    alert_rules: Mapped[list["AlertRule"]] = relationship(back_populates="parking", cascade="all, delete-orphan")


class Spot(Base):
    __tablename__ = "spots"
    __table_args__ = (UniqueConstraint("parking_id", "spot_id", name="uk_parking_spot"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    parking_id: Mapped[int] = mapped_column(ForeignKey("parkings.id", ondelete="CASCADE"), nullable=False)
    spot_id: Mapped[str] = mapped_column(String(32), nullable=False)
    polygon_json: Mapped[list] = mapped_column(JsonType, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    parking: Mapped["Parking"] = relationship(back_populates="spots")
    observations: Mapped[list["Observation"]] = relationship(back_populates="spot", cascade="all, delete-orphan")


class Observation(Base):
    __tablename__ = "observations"
    __table_args__ = (Index("ix_obs_spot_time", "spot_pk", "observed_at"),)

    id: Mapped[int] = mapped_column(BigIntType, primary_key=True, autoincrement=True)
    spot_pk: Mapped[int] = mapped_column(ForeignKey("spots.id", ondelete="CASCADE"), nullable=False)
    session_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    state: Mapped[str] = mapped_column(String(16), nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    video_time_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    processed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    spot: Mapped["Spot"] = relationship(back_populates="observations")


class AlertRule(Base):
    __tablename__ = "alert_rules"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    parking_id: Mapped[int] = mapped_column(ForeignKey("parkings.id", ondelete="CASCADE"), nullable=False)
    threshold_pct: Mapped[int] = mapped_column(Integer, nullable=False, default=90)
    hold_seconds: Mapped[int] = mapped_column(Integer, nullable=False, default=10)
    reactivation_pct: Mapped[int] = mapped_column(Integer, nullable=False, default=80)
    recipient_email: Mapped[str] = mapped_column(String(255), nullable=False)
    is_armed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    parking: Mapped["Parking"] = relationship(back_populates="alert_rules")
    events: Mapped[list["AlertEvent"]] = relationship(back_populates="rule", cascade="all, delete-orphan")


class AlertEvent(Base):
    __tablename__ = "alert_events"

    id: Mapped[int] = mapped_column(BigIntType, primary_key=True, autoincrement=True)
    rule_id: Mapped[int] = mapped_column(ForeignKey("alert_rules.id", ondelete="CASCADE"), nullable=False)
    occupancy_pct: Mapped[float] = mapped_column(Float, nullable=False)
    channel: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    triggered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    rule: Mapped["AlertRule"] = relationship(back_populates="events")


class AdminUser(Base):
    __tablename__ = "admin_users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False, default="admin")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

