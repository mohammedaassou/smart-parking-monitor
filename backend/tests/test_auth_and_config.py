import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import backend.db.session as db_session
import backend.main as main_module
from backend.config import get_settings
from backend.db.repository import ParkingRepository
from backend.db.session import Base, get_db
from backend.services.security import seed_default_admin


@pytest.fixture()
def client(monkeypatch):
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

    with TestClient(app) as test_client:
        yield test_client

    get_settings.cache_clear()


def _login_admin(client: TestClient) -> dict[str, str]:
    resp = client.post("/auth/login", json={"username": "admin", "password": "supersecret"})
    assert resp.status_code == 200
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_health_endpoint(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_unauthenticated_config_rejected_r14(client: TestClient):
    assert client.put("/api/spots", json={"spots": []}).status_code == 401
    assert client.get("/api/settings").status_code == 401
    assert client.put(
        "/api/settings",
        json={
            "parking_name": "Lot A",
            "source_type": "mp4",
            "source_uri": "/data/videos/a.mp4",
            "threshold_pct": 90,
            "hold_seconds": 10,
            "reactivation_pct": 80,
            "recipient_email": "mgr@example.com",
        },
    ).status_code == 401


def test_wrong_password_rejected_r14(client: TestClient):
    resp = client.post("/auth/login", json={"username": "admin", "password": "wrong"})
    assert resp.status_code == 401


def test_admin_login_cookie_and_me(client: TestClient):
    resp = client.post("/auth/login", json={"username": "admin", "password": "supersecret"})
    assert resp.status_code == 200
    me_resp = client.get("/auth/me")
    assert me_resp.status_code == 200
    assert me_resp.json()["username"] == "admin"


def test_spots_reject_duplicate_ids_r1(client: TestClient):
    headers = _login_admin(client)
    payload = {
        "spots": [
            {"spot_id": "P-01", "polygon": [[0, 0], [50, 0], [50, 80], [0, 80]]},
            {"spot_id": "p-01", "polygon": [[60, 0], [110, 0], [110, 80], [60, 80]]},
        ]
    }
    resp = client.put("/api/spots", json=payload, headers=headers)
    assert resp.status_code == 422


def test_spots_persist_and_reload_r1(client: TestClient):
    headers = _login_admin(client)
    payload = {
        "spots": [
            {"spot_id": "P-01", "polygon": [[0, 0], [50, 0], [50, 80], [0, 80]]},
            {"spot_id": "P-02", "polygon": [[60, 0], [110, 0], [110, 80], [60, 80]]},
        ]
    }
    put_resp = client.put("/api/spots", json=payload, headers=headers)
    assert put_resp.status_code == 200
    assert [s["spot_id"] for s in put_resp.json()] == ["P-01", "P-02"]

    get_resp = client.get("/api/spots")
    assert get_resp.status_code == 200
    assert len(get_resp.json()) == 2
    assert get_resp.json()[1]["polygon"] == [[60, 0], [110, 0], [110, 80], [60, 80]]


def test_settings_hysteresis_validation_and_update(client: TestClient):
    headers = _login_admin(client)
    bad = {
        "parking_name": "Lot A",
        "source_type": "rtsp",
        "source_uri": "rtsp://stream-sim:8554/parking",
        "threshold_pct": 85,
        "hold_seconds": 10,
        "reactivation_pct": 85,
        "recipient_email": "mgr@example.com",
    }
    assert client.put("/api/settings", json=bad, headers=headers).status_code == 422

    good = {**bad, "reactivation_pct": 75}
    ok_resp = client.put("/api/settings", json=good, headers=headers)
    assert ok_resp.status_code == 200
    assert ok_resp.json()["source_type"] == "rtsp"
    assert ok_resp.json()["reactivation_pct"] == 75
