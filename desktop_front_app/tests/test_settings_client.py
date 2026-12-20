"""Verify the authenticated alert settings exchange (R5, R11, R14)."""
import json

import httpx
import pytest

from desktop_front_app.services.settings_client import (
    AlertSettings,
    SettingsClient,
    SettingsError,
)

SAVED_SETTINGS = {
    "parking_name": "North lot",
    "source_type": "mp4",
    "source_uri": "/data/videos/north.mp4",
    "recipient_email": "operator@example.org",
    "threshold_pct": 90,
    "hold_seconds": 10,
    "reactivation_pct": 80,
}


def test_save_preserves_the_latest_parking_and_video_settings():
    # Someone changes the video source after the settings tab was opened.
    saved = SAVED_SETTINGS.copy()
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/settings"
        assert request.headers["Authorization"] == "Bearer admin-token"
        if request.method == "PUT":
            payload = json.loads(request.content)
            sent.append(payload)
            saved.update(payload)
        return httpx.Response(200, json=saved)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = SettingsClient("http://backend.test/", http_client)
        previous = client.load("admin-token")
        saved.update(parking_name="South lot", source_uri="/data/videos/south.mp4")
        result = client.save("admin-token", AlertSettings("manager@example.org", 85, 7, 75))
        reopened = client.load("admin-token")

    assert previous == AlertSettings("operator@example.org", 90, 10, 80)
    assert sent == [{
        "parking_name": "South lot",
        "source_type": "mp4",
        "source_uri": "/data/videos/south.mp4",
        "recipient_email": "manager@example.org",
        "threshold_pct": 85,
        "hold_seconds": 7,
        "reactivation_pct": 75,
    }]
    assert result == reopened == AlertSettings("manager@example.org", 85, 7, 75)


@pytest.mark.parametrize("status_code", [401, 403])
def test_save_stops_before_put_when_the_session_cannot_read_settings(status_code):
    # The authenticated read must succeed before trying to replace settings.
    methods: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        return httpx.Response(status_code)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = SettingsClient("http://backend.test", http_client)
        with pytest.raises(SettingsError, match="Sign in again"):
            client.save("expired", AlertSettings("operator@example.org", 90, 10, 80))

    assert methods == ["GET"]


def test_backend_validation_message_is_available_to_the_form():
    # The backend can reject an out-of-range value even after opening the form.
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json=SAVED_SETTINGS)
        return httpx.Response(422, json={
            "detail": [{"loc": ["body", "hold_seconds"], "msg": "Hold time must be zero or greater"}],
        })

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = SettingsClient("http://backend.test", http_client)
        with pytest.raises(SettingsError, match="Hold time must be zero or greater"):
            client.save("admin-token", AlertSettings("operator@example.org", 90, -1, 80))


def test_unreachable_backend_returns_a_readable_settings_error():
    # An offline backend should surface a retryable message in Settings.
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = SettingsClient("http://backend.test", http_client)
        with pytest.raises(SettingsError, match="Could not reach the backend"):
            client.load("admin-token")
