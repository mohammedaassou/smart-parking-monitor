import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import backend.db.session as db_session
import backend.main as main_module
from backend.config import get_settings
from backend.db.models import AlertEvent, Observation
from backend.db.repository import ParkingRepository
from backend.db.session import Base, get_db
from backend.services.alerts import AlertEngine
from backend.services.mqtt_worker import process_observation_payload
from backend.services.security import seed_default_admin


class SpyNotifier:
    def __init__(self) -> None:
        self.calls: list[tuple[str, float, int]] = []

    def send_threshold_alert(self, recipient: str, occupancy_pct: float, threshold_pct: int) -> str:
        self.calls.append((recipient, occupancy_pct, threshold_pct))
        return "sent"


@pytest.fixture()
def api_env(monkeypatch):
    monkeypatch.setenv("APP_SECRET_KEY", "test-secret-key-at-least-32-bytes-long!")
    monkeypatch.setenv("ADMIN_USERNAME", "admin")
    monkeypatch.setenv("ADMIN_PASSWORD", "supersecret")
    get_settings.cache_clear()

    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(bind=test_engine)

    monkeypatch.setattr(db_session, "engine", test_engine)
    monkeypatch.setattr(db_session, "SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(main_module, "engine", test_engine)
    monkeypatch.setattr(main_module, "SessionLocal", TestingSessionLocal)

    # Prevent background MQTT socket connection during unit tests
    monkeypatch.setattr(main_module.MQTTConsumerWorker, "start", lambda self: None)
    monkeypatch.setattr(main_module.MQTTConsumerWorker, "stop", lambda self: None)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app = main_module.create_app()
    app.dependency_overrides[get_db] = override_get_db

    with TestingSessionLocal() as db:
        ParkingRepository(db).ensure_defaults()
        seed_default_admin(db)

    with TestClient(app) as client:
        yield client, TestingSessionLocal

    get_settings.cache_clear()


def _configure_10_spots(client: TestClient) -> None:
    login = client.post("/auth/login", json={"username": "admin", "password": "supersecret"})
    assert login.status_code == 200
    spots = [
        {"spot_id": f"P-{i:02d}", "polygon": [[i * 20, 0], [i * 20 + 15, 0], [i * 20 + 15, 40], [i * 20, 40]]}
        for i in range(1, 11)
    ]
    assert client.put("/api/spots", json={"spots": spots}).status_code == 200


def test_root_redirects_to_docs(api_env):
    client, _ = api_env
    resp = client.get("/", follow_redirects=False)
    assert resp.status_code in (302, 307)
    assert resp.headers["location"] == "/docs"


def test_observation_persistence_status_and_alerts_r4_r5_r6_r9(api_env):
    client, SessionLocal = api_env
    _configure_10_spots(client)

    # Reduce hold_seconds to 0 for immediate V1 threshold episode test
    client.put(
        "/api/settings",
        json={
            "parking_name": "Parking Test",
            "source_type": "mp4",
            "source_uri": "/data/videos/sample.mp4",
            "threshold_pct": 90,
            "hold_seconds": 0,
            "reactivation_pct": 80,
            "recipient_email": "manager@example.com",
        },
    )

    spy = SpyNotifier()
    engine = AlertEngine(notifier=spy)
    sid = str(uuid.uuid4())
    t0 = datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc)

    # Set 8 occupied, 2 vacant -> 80% (no alert)
    for i in range(1, 11):
        state = "occupied" if i <= 8 else "vacant"
        process_observation_payload(
            {
                "spot_id": f"P-{i:02d}",
                "state": state,
                "confidence": 0.95,
                "video_time_sec": 12.5,
                "observed_at": (t0 + timedelta(seconds=i)).isoformat(),
                "session_id": sid,
            },
            engine,
            session_factory=SessionLocal,
        )

    status_resp = client.get("/api/status").json()
    assert status_resp["occupied"] == 8
    assert status_resp["vacant"] == 2
    assert status_resp["occupancy_pct"] == 80.0
    assert len(spy.calls) == 0

    # Cross 80% -> 90%: triggers exactly 1 Resend alert
    process_observation_payload(
        {
            "spot_id": "P-09",
            "state": "occupied",
            "confidence": 0.96,
            "video_time_sec": 15.0,
            "observed_at": (t0 + timedelta(seconds=20)).isoformat(),
            "session_id": sid,
        },
        engine,
        session_factory=SessionLocal,
    )
    assert len(spy.calls) == 1
    assert spy.calls[0] == ("manager@example.com", 90.0, 90)

    # Staying >= 90% (100%) must NOT repeat alert
    process_observation_payload(
        {
            "spot_id": "P-10",
            "state": "occupied",
            "confidence": 0.92,
            "video_time_sec": 16.0,
            "observed_at": (t0 + timedelta(seconds=22)).isoformat(),
            "session_id": sid,
        },
        engine,
        session_factory=SessionLocal,
    )
    assert len(spy.calls) == 1

    # Verify video_time_sec and processed_at stored separately (R6) and Resend event logged
    with SessionLocal() as db:
        obs = db.scalars(select(Observation)).all()
        assert len(obs) == 12
        assert obs[-1].video_time_sec == 16.0
        events = db.scalars(select(AlertEvent)).all()
        assert [e.channel for e in events] == ["resend"]

    # If a spot becomes unknown -> rate unavailable, never counted as vacant (R9)
    process_observation_payload(
        {
            "spot_id": "P-01",
            "state": "unknown",
            "observed_at": (t0 + timedelta(seconds=30)).isoformat(),
            "session_id": sid,
        },
        engine,
        session_factory=SessionLocal,
    )
    st_unknown = client.get("/api/status").json()
    assert st_unknown["rate_available"] is False
    assert st_unknown["occupancy_pct"] is None
    assert st_unknown["unknown"] == 1
    assert st_unknown["vacant"] == 0


def test_history_validation_and_query_r7(api_env):
    client, SessionLocal = api_env
    _configure_10_spots(client)

    spy = SpyNotifier()
    engine = AlertEngine(notifier=spy)
    t0 = datetime(2026, 12, 12, 10, 0, 0, tzinfo=timezone.utc)
    process_observation_payload(
        {"spot_id": "P-01", "state": "occupied", "observed_at": t0.isoformat()},
        engine,
        session_factory=SessionLocal,
    )

    # Invalid period (start >= end) rejected cleanly
    bad = client.get(
        "/api/history",
        params={"start": "2026-12-12T12:00:00Z", "end": "2026-12-12T11:00:00Z"},
    )
    assert bad.status_code == 400

    # Valid period returns matching observation
    ok = client.get(
        "/api/history",
        params={"start": "2026-12-12T09:00:00Z", "end": "2026-12-12T11:00:00Z"},
    )
    assert ok.status_code == 200
    assert ok.json()["count"] == 1
    assert ok.json()["items"][0]["spot_id"] == "P-01"
