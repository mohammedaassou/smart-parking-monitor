"""Exercise the desktop Settings tab without starting playback or sending email."""
import time
from tkinter import TclError

import customtkinter as ctk
import pytest

from desktop_front_app.main import ParkingDesktopApp
from desktop_front_app.services.auth_client import AuthSession
from desktop_front_app.services.settings_client import AlertSettings
from vision_service.config import VisionSettings


ORIGINAL_RULE = AlertSettings("operator@example.org", 90, 10, 80)
SESSION = AuthSession(access_token="admin-token", username="admin", role="admin")


@pytest.fixture
def desktop_app(monkeypatch, tmp_path):
    try:
        root = ctk.CTk()
    except TclError as exc:
        pytest.skip(f"Tk window unavailable: {str(exc).splitlines()[0]}")
    root.withdraw()
    monkeypatch.setattr(ParkingDesktopApp, "start", lambda _app: None)
    app = ParkingDesktopApp(root, VisionSettings(), tmp_path / "lot.mp4")
    try:
        yield app
    finally:
        app.shutdown()


def wait_for_status(app: ParkingDesktopApp, text: str) -> None:
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        app.root.update()
        if app.settings_section.status.cget("text") == text:
            return
        time.sleep(0.01)
    pytest.fail(f"Expected {text!r}, got {app.settings_section.status.cget('text')!r}")


def test_settings_tab_loads_and_saves_for_the_signed_in_admin(desktop_app, monkeypatch):
    # Open the tab, send a valid edit, then reopen it from Live Occupancy.
    app = desktop_app
    section = app.settings_section
    stored = ORIGINAL_RULE
    saves = []

    def load(token):
        assert token == SESSION.access_token
        return stored

    def save(token, settings):
        nonlocal stored
        assert token == SESSION.access_token
        stored = settings
        saves.append(settings)
        return stored

    monkeypatch.setattr(section._client, "load", load)
    monkeypatch.setattr(section._client, "save", save)

    app.switch_section("settings")
    assert not section.winfo_manager()
    app._handle_login_success(SESSION)
    app.navbar._handle_tab_change("Settings")
    wait_for_status(app, "Settings loaded.")

    email = section.entries["recipient_email"]
    assert email.get() == "operator@example.org"
    email.delete(0, "end")
    email.insert(0, "manager@example.org")
    section.save()
    wait_for_status(app, "Settings saved.")

    assert saves == [AlertSettings("manager@example.org", 90, 10, 80)]
    app.switch_section("live")
    app.switch_section("settings")
    wait_for_status(app, "Settings loaded.")
    assert email.get() == "manager@example.org"

    app.logout()
    assert email.get() == ""
    assert app.state.active_section == "live"


def test_invalid_reactivation_threshold_does_not_start_a_save(desktop_app, monkeypatch):
    # A threshold equal to the occupancy threshold cannot rearm the alert rule.
    app = desktop_app
    section = app.settings_section
    saves = []
    monkeypatch.setattr(section._client, "load", lambda _token: ORIGINAL_RULE)
    monkeypatch.setattr(section._client, "save", lambda *args: saves.append(args))
    app._handle_login_success(SESSION)
    app.switch_section("settings")
    wait_for_status(app, "Settings loaded.")

    entry = section.entries["reactivation_pct"]
    entry.delete(0, "end")
    entry.insert(0, "90")
    section.save()

    assert saves == []
    assert section.status.cget("text") == "Reactivation threshold must be lower than occupancy threshold."
