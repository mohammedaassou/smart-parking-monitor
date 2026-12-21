"""Unit tests for CustomTkinter desktop_front_app state, services, components, and sections."""
import json
from pathlib import Path

import customtkinter as ctk
import cv2
import httpx
import numpy as np
import pytest

from desktop_front_app.components import ModelControls, Navbar, StatusPills
from desktop_front_app.main import ParkingDesktopApp, parse_args
from desktop_front_app.sections.draw_section import (
    canvas_rect_to_frame_rect,
    compute_canvas_geometry,
)
from desktop_front_app.services.auth_client import AuthError, AuthSession, login_admin
from desktop_front_app.services.inference import (
    LiveInferenceService,
    format_model_label,
)
from desktop_front_app.services.playback import (
    VideoPlaybackService,
    compute_playback_step,
    parse_speed_label,
)
from desktop_front_app.services.spots_io import (
    SpotsIOService,
    load_initial_spots,
    read_first_frame,
)
from desktop_front_app.state import (
    AppState,
    append_spot_rect,
    bgr_to_pil_image,
    fit_frame_size,
    summarize_states,
)
from vision_service.config import VisionSettings
from vision_service.predictors import SpotPrediction, SpotZone


def _make_sample_video(video_path: Path, frames: int = 6, fps: float = 10.0) -> Path:
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120))
    for i in range(frames):
        writer.write(np.full((120, 160, 3), i * 35, dtype=np.uint8))
    writer.release()
    return video_path


def test_state_spot_helpers_and_pil_conversion():
    spots: list[dict] = []
    assert append_spot_rect(spots, 0, 0, 5, 5) is None  # Too small (<10px)
    added = append_spot_rect(spots, 50, 40, 10, 10)
    assert added == {"spot_id": "P-01", "polygon": [[10, 10], [50, 10], [50, 40], [10, 40]]}

    img = np.zeros((120, 240, 3), dtype=np.uint8)
    assert fit_frame_size(1920, 1080, 960, 540) == (960, 540)
    pil_img = bgr_to_pil_image(img, target_size=(120, 60))
    assert pil_img.size == (120, 60)
    assert pil_img.mode == "RGB"


def test_spots_io_and_playback_services(tmp_path: Path):
    video = _make_sample_video(tmp_path / "lot.mp4")
    first = read_first_frame(video)
    assert first.shape == (120, 160, 3)

    state = AppState(video_path=video)
    cfg = VisionSettings(backend_api_url="http://offline.invalid")
    spots_io = SpotsIOService(cfg, state)

    assert spots_io.add_rect(10, 10, 50, 50, 160, 120, auto_push=False) is not None
    assert spots_io.add_rect(60, 10, 100, 50, 160, 120, auto_push=False) is not None
    assert (tmp_path / "spots.json").is_file()
    assert (tmp_path / "mask.png").is_file()
    assert len(state.spots) == 2

    removed = spots_io.undo_last(160, 120, auto_push=False)
    assert removed is not None and removed["spot_id"] == "P-02"
    assert spots_io.clear_all(160, 120, auto_push=False) == 1

    # Import binary mask PNG back into state
    mask = np.zeros((120, 160), dtype=np.uint8)
    cv2.rectangle(mask, (15, 15), (55, 55), 255, -1)
    mask_path = tmp_path / "custom_mask.png"
    cv2.imwrite(str(mask_path), mask)
    imported, synced = spots_io.import_mask(mask_path, auto_push=False)
    assert synced is False
    assert len(imported) == 1

    # Playback at 1x speed reads frame cleanly
    playback = VideoPlaybackService(state)
    playback.open_video(video)
    frame, vsec, wait_sec = playback.next_frame_if_due()
    assert frame is not None and vsec >= 0.0 and wait_sec > 0.0
    playback.set_speed("2x")
    assert state.speed_label == "2x"
    playback.set_playing(False)
    paused_frame, _, _ = playback.next_frame_if_due()
    assert paused_frame is None
    playback.close()


def test_inference_service_and_ctk_components():
    class _FakePredictor:
        def __init__(self) -> None:
            self.last_detections: list = []

        def predict(self, frame, spots):
            return [
                SpotPrediction(spot_id=s.spot_id, state="vacant", confidence=0.95, overlap_score=0.0)
                for s in spots
            ]

    state = AppState(
        spots=[{"spot_id": "P-01", "polygon": [[0, 0], [20, 0], [20, 20], [0, 20]]}],
        latest_frame=np.zeros((64, 64, 3), dtype=np.uint8),
    )
    service = LiveInferenceService(VisionSettings(), state)
    service._predictor = _FakePredictor()
    assert service.run_once() is True
    assert state.spot_states == {"P-01": "vacant"}
    assert state.summary() == (1, 0, 1, "0.0%")

    root = ctk.CTk()
    root.withdraw()
    try:
        navbar = Navbar(root, active_section="draw", video_name="parking_cctv.mp4")
        navbar.set_section("live")
        navbar.set_video_name("sample.mp4")
        assert navbar.section_tabs.get() == "Live Occupancy"
        assert navbar.video_chip.cget("text") == "sample.mp4"

        pills = StatusPills(root)
        pills.update_stats(total=10, occupied=3, vacant=7, rate="30.0%", video_time_sec=4.2, mqtt_active=True)
        assert pills.occ_label.cget("text") == "Occupied: 3"
        assert pills.vac_label.cget("text") == "Free: 7"
        assert pills.mqtt_label.cget("text") == "MQTT: Live"

        controls = ModelControls(root, model_label="parking-models@champion")
        assert controls.model_badge.cget("text") == "Model: parking-models@champion"
        controls.set_model_label("Fallback (yolov8n-obb.pt)")
        assert controls.model_badge.cget("text") == "Model: Fallback (yolov8n-obb.pt)"
        controls.set_playing(False)
        assert controls.play_btn.cget("text") == "Play"
    finally:
        root.destroy()


def test_desktop_front_app_registry_model_spots_fallback_and_1x_playback_math(tmp_path: Path, monkeypatch):
    import time

    spots = [
        SpotZone(spot_id="P-01", polygon=[[0, 0], [10, 0], [10, 10], [0, 10]]),
        SpotZone(spot_id="P-02", polygon=[[20, 0], [30, 0], [30, 10], [20, 10]]),
    ]
    assert summarize_states(spots, {"P-01": "occupied", "P-02": "vacant"}) == (1, 1, "50.0%")
    assert summarize_states(spots, {"P-01": "occupied"}) == (1, 0, "Pending")
    assert summarize_states([], {}) == (0, 0, "No spots")

    vid = tmp_path / "demo.mp4"
    (tmp_path / "spots.json").write_text(
        json.dumps({"spots": [{"spot_id": "P-01", "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]]}]}),
        encoding="utf-8",
    )
    loaded = load_initial_spots("http://offline.invalid", vid)
    assert [s.spot_id for s in loaded] == ["P-01"]

    class _FakeMLflowPredictor:
        def __init__(self, model_path: str) -> None:
            self.model_path = model_path

        def predict(self, frame, spot_list):
            return []

    cfg = VisionSettings(mlflow_tracking_uri="http://localhost:5001", yolo_model_path="yolov8n-obb.pt")
    mlflow_pred = _FakeMLflowPredictor("/tmp/mlartifacts/1/model_weights/best.pt")
    fallback_pred = _FakeMLflowPredictor("yolov8n-obb.pt")
    assert format_model_label(cfg, mlflow_pred) == "parking-models@champion"
    assert format_model_label(cfg, fallback_pred) == "Fallback (yolov8n-obb.pt)"

    monkeypatch.setattr("desktop_front_app.services.inference.load_predictor", lambda _cfg: mlflow_pred)
    state = AppState(video_path=vid)
    inf = LiveInferenceService(cfg, state)
    inf.load_champion_async()
    deadline = time.monotonic() + 2.0
    while inf._predictor is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert inf._predictor is mlflow_pred
    assert state.model_label == "parking-models@champion"

    assert parse_speed_label("1x") == 1.0
    assert parse_speed_label("0.5x") == 0.5
    assert parse_speed_label("2x") == 2.0
    assert parse_speed_label("bad") == 1.0

    grab, wait_ms = compute_playback_step(frame_idx=0, fps=25.0, wall_elapsed_sec=0.0, speed=1.0)
    assert grab == 0 and wait_ms == 40

    grab, wait_ms = compute_playback_step(frame_idx=1, fps=25.0, wall_elapsed_sec=0.010, speed=1.0)
    assert grab == -1 and 25 <= wait_ms <= 35

    grab, _ = compute_playback_step(frame_idx=1, fps=25.0, wall_elapsed_sec=0.120, speed=1.0)
    assert grab == 2

    grab, _ = compute_playback_step(frame_idx=1, fps=25.0, wall_elapsed_sec=0.120, speed=2.0)
    assert grab == 5


def test_draw_and_live_sections_plus_main_controller(tmp_path: Path):
    video = _make_sample_video(tmp_path / "angled.mp4")

    disp_w, disp_h, scale = compute_canvas_geometry(1920, 1080, max_width=960, max_height=540)
    assert (disp_w, disp_h) == (960, 540)
    assert scale == 0.5
    assert canvas_rect_to_frame_rect((100, 50), (20, 10), scale=0.5, frame_width=1920, frame_height=1080) == (
        40,
        20,
        200,
        100,
    )

    cfg = VisionSettings(backend_api_url="http://offline.invalid")
    root = ctk.CTk()
    root.withdraw()
    app = ParkingDesktopApp(root=root, cfg=cfg, video_path=video, speed=1.0)
    try:
        app.open_video(video)
        app.switch_section("draw")
        assert app.state.active_section == "draw"
        assert len(app.draw_section.canvas.find_withtag("bg")) == 1

        # Add a spot and confirm Canvas overlay + LiveSection render cleanly
        assert app.spots_io.add_rect(10, 10, 50, 50, 160, 120, auto_push=False) is not None
        app.draw_section.refresh_canvas("Added P-01")
        assert len(app.draw_section.canvas.find_withtag("overlay")) >= 1

        app.switch_section("live")
        assert app.state.active_section == "live"
        wait_sec = app.live_section.render_next_frame(app.playback)
        assert wait_sec > 0.0
        assert app.live_section._current_image is not None

        app.toggle_play()
        assert app.state.playing is False
        assert app.controls.play_btn.cget("text") == "Play"
    finally:
        app.shutdown()

    args = parse_args(["--video", str(video), "--speed", "2x"])
    assert args.video == str(video)
    assert args.speed == 2.0


def test_playback_auto_restart_and_eof_pause(tmp_path: Path):
    video = _make_sample_video(tmp_path / "loop.mp4", frames=4, fps=10.0)
    state = AppState(video_path=video, auto_restart=True)
    playback = VideoPlaybackService(state)
    playback.open_video(video)

    # Simulate jumping past the 4-frame clip (t=1.0s on 0.4s video -> EOF -> auto-restarts at frame 0)
    playback._wall_anchor -= 1.0
    frame, vsec, _ = playback.next_frame_if_due()
    assert frame is not None
    assert vsec == 0.0
    assert state.playing is True

    # With auto_restart disabled, reaching EOF pauses cleanly instead of looping
    state.auto_restart = False
    playback._last_render_wall = 0.0
    playback._wall_anchor -= 1.0
    end_frame, _, _ = playback.next_frame_if_due()
    assert end_frame is None
    assert state.playing is False
    playback.close()


def test_desktop_auth_gate_login_and_logout(tmp_path: Path):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/auth/login":
            body = json.loads(request.content.decode("utf-8"))
            if body["username"] == "admin" and body["password"] == "secret":
                return httpx.Response(
                    200, json={"access_token": "jwt-123", "token_type": "bearer", "username": "admin", "role": "admin"}
                )
            return httpx.Response(401, json={"detail": "Invalid username or password"})
        if request.url.path == "/api/spots":
            assert request.headers.get("Authorization") == "Bearer jwt-123"
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    session = login_admin("http://backend:8000", "admin", "secret", http_client=mock_client)
    assert session == AuthSession(access_token="jwt-123", username="admin", role="admin")

    with pytest.raises(AuthError, match="Invalid username or password"):
        login_admin("http://backend:8000", "admin", "wrong", http_client=mock_client)

    with pytest.raises(AuthError, match="Enter both"):
        login_admin("http://backend:8000", "", "secret")

    # Verify SpotsIOService reuses logged-in JWT Bearer token directly
    state = AppState(video_path=tmp_path / "lot.mp4", auth_token="jwt-123")
    spots_io = SpotsIOService(VisionSettings(backend_api_url="http://backend:8000"), state)
    assert spots_io._push_with_token([{"spot_id": "P-01", "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]]}], "jwt-123", http_client=mock_client) is True

    # App must boot locked on LoginSection until authentication succeeds
    video = _make_sample_video(tmp_path / "auth_gate.mp4")
    root = ctk.CTk()
    root.withdraw()
    app = ParkingDesktopApp(root=root, cfg=VisionSettings(backend_api_url="http://offline.invalid"), video_path=video)
    try:
        assert app._authenticated is False
        assert app.state.auth_token is None

        app._handle_login_success(session)
        assert app._authenticated is True
        assert app.state.auth_token == "jwt-123"
        assert app.navbar.user_chip.cget("text") == "@admin"

        app.logout()
        assert app._authenticated is False
        assert app.state.auth_token is None
        assert app.navbar.user_chip.cget("text") == ""
    finally:
        app.shutdown()


def test_login_section_submit_updates_ui_on_main_thread(tmp_path: Path, monkeypatch):
    import time

    video = _make_sample_video(tmp_path / "ui_login.mp4")
    root = ctk.CTk()
    root.withdraw()
    app = ParkingDesktopApp(root=root, cfg=VisionSettings(backend_api_url="http://offline.invalid"), video_path=video)
    try:
        def fake_login(_url: str, user: str, pwd: str) -> AuthSession:
            if user == "admin" and pwd == "ok":
                return AuthSession(access_token="tok-ok", username="admin", role="admin")
            raise AuthError("Invalid username or password")

        monkeypatch.setattr("desktop_front_app.sections.login_section.login_admin", fake_login)

        # 1. Invalid password -> error shown and Sign In button re-enabled cleanly
        app.login_section.username_entry.insert(0, "admin")
        app.login_section.password_entry.insert(0, "bad")
        app.login_section.submit()
        deadline = time.monotonic() + 2.0
        while app.login_section._submitting and time.monotonic() < deadline:
            root.update()
            time.sleep(0.01)
        root.update()
        assert app.login_section.error_label.cget("text") == "Invalid username or password"
        assert app.login_section.login_btn.cget("text") == "Sign In"
        assert app._authenticated is False

        # 2. Valid credentials -> unlocks main workspace and authenticates
        app.login_section.password_entry.delete(0, "end")
        app.login_section.password_entry.insert(0, "ok")
        app.login_section.submit()
        deadline = time.monotonic() + 2.0
        while app.login_section._submitting and time.monotonic() < deadline:
            root.update()
            time.sleep(0.01)
        root.update()
        assert app._authenticated is True
        assert app.state.auth_token == "tok-ok"
    finally:
        app.shutdown()


def test_inference_service_mqtt_snapshot_throttle():
    class _FakePredictor:
        def __init__(self) -> None:
            self.last_detections: list = []

        def predict(self, frame, spots):
            return [
                SpotPrediction(spot_id=s.spot_id, state="occupied", confidence=0.9, overlap_score=0.8)
                for s in spots
            ]

    published: list[str] = []
    state = AppState(
        spots=[{"spot_id": "P-01", "polygon": [[0, 0], [20, 0], [20, 20], [0, 20]]}],
        latest_frame=np.zeros((64, 64, 3), dtype=np.uint8),
        mqtt_enabled=True,
        mqtt_connected=True,
    )
    service = LiveInferenceService(VisionSettings(), state, mqtt_interval_sec=2.0)
    service._predictor = _FakePredictor()
    service.publisher.publish_observation = lambda **kw: published.append(kw["spot_id"])  # type: ignore[method-assign]

    # First run_once sends 1 snapshot; immediate second run_once skips redundant MQTT flood
    assert service.run_once() is True
    assert service.run_once() is True
    assert published == ["P-01"]

    # Advancing clock past interval triggers next clean snapshot
    service._last_mqtt_publish -= 2.5
    assert service.run_once() is True
    assert published == ["P-01", "P-01"]


def test_load_for_video_auto_seeds_empty_backend_with_active_jwt(tmp_path: Path):
    video = _make_sample_video(tmp_path / "lot.mp4")
    (tmp_path / "spots.json").write_text(
        json.dumps({"spots": [{"spot_id": "P-01", "polygon": [[0, 0], [20, 0], [20, 20], [0, 20]]}]}),
        encoding="utf-8",
    )
    pushed: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/spots" and request.method == "GET":
            return httpx.Response(200, json=[])
        if request.url.path == "/api/spots" and request.method == "PUT":
            assert request.headers.get("Authorization") == "Bearer jwt-first-run"
            pushed.extend(json.loads(request.content.decode("utf-8"))["spots"])
            return httpx.Response(200, json=pushed)
        return httpx.Response(404)

    state = AppState(video_path=video, auth_token="jwt-first-run")
    spots_io = SpotsIOService(VisionSettings(backend_api_url="http://backend:8000"), state)
    loaded = spots_io.load_for_video(video, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert [s["spot_id"] for s in loaded] == ["P-01"]
    assert [s["spot_id"] for s in pushed] == ["P-01"]


def test_draw_section_small_spot_label_and_save_mask_dialog(tmp_path: Path, monkeypatch):
    video = _make_sample_video(tmp_path / "lot.mp4")
    export_dir = tmp_path / "exports"
    chosen_file = export_dir / "custom_mask.png"
    dialog_calls: list[dict] = []

    def fake_asksaveasfilename(**kwargs) -> str:
        dialog_calls.append(kwargs)
        return str(chosen_file)

    monkeypatch.setattr("desktop_front_app.main.filedialog.asksaveasfilename", fake_asksaveasfilename)

    cfg = VisionSettings(backend_api_url="http://offline.invalid")
    root = ctk.CTk()
    root.withdraw()
    app = ParkingDesktopApp(root=root, cfg=cfg, video_path=video, speed=1.0)
    try:
        app.open_video(video)
        app.switch_section("draw")
        assert app.spots_io.add_rect(10, 10, 50, 50, 160, 120, auto_push=False) is not None
        app.draw_section.refresh_canvas("Added P-01")

        # Verify P-xx spot labels use compact font size 7
        text_items = [
            item for item in app.draw_section.canvas.find_withtag("overlay")
            if app.draw_section.canvas.type(item) == "text"
        ]
        assert len(text_items) == 1
        assert app.draw_section.canvas.itemcget(text_items[0], "font") == "Helvetica 7"

        # Trigger Save Mask (.png) button callback and confirm folder dialog + exported PNG
        assert app.draw_section.save_mask_btn.cget("text") == "Save Mask (.png)"
        app.draw_section._handle_save_mask()
        assert len(dialog_calls) == 1
        assert dialog_calls[0]["initialdir"] == str(video.parent)
        assert dialog_calls[0]["initialfile"] == "mask.png"
        assert chosen_file.is_file()

        exported = cv2.imread(str(chosen_file), cv2.IMREAD_GRAYSCALE)
        assert exported is not None
        assert exported.shape == (120, 160)
        assert int(exported[30, 30]) == 255
        assert int(exported[0, 0]) == 0
    finally:
        app.shutdown()


def test_pick_video_resets_old_spots_prompts_draw_spots_and_grafana_redirect(tmp_path: Path, monkeypatch):
    video1 = _make_sample_video(tmp_path / "lot1.mp4")
    video2 = _make_sample_video(tmp_path / "lot2.mp4")

    pushed_payloads: list[list[dict]] = []
    prompts: list[tuple[str, str]] = []
    opened_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/spots" and request.method == "PUT":
            pushed_payloads.append(json.loads(request.content.decode("utf-8"))["spots"])
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    state_only = AppState(
        spots=[{"spot_id": "P-01", "polygon": [[0, 0], [20, 0], [20, 20], [0, 20]]}],
        spot_states={"P-01": "occupied"},
        auth_token="jwt-token",
    )
    io_service = SpotsIOService(VisionSettings(backend_api_url="http://backend:8000"), state_only)
    assert io_service.reset_spots(http_client=mock_client) is True
    assert state_only.spots == []
    assert state_only.spot_states == {}
    assert pushed_payloads == [[]]

    monkeypatch.setattr("desktop_front_app.main.filedialog.askopenfilename", lambda **_kw: str(video2))

    def fake_askyesno(title: str, message: str) -> bool:
        prompts.append((title, message))
        return True

    monkeypatch.setattr("desktop_front_app.main.messagebox.askyesno", fake_askyesno)
    monkeypatch.setattr("desktop_front_app.main.webbrowser.open", lambda url: opened_urls.append(url) or True)

    cfg = VisionSettings(backend_api_url="http://offline.invalid")
    root = ctk.CTk()
    root.withdraw()
    app = ParkingDesktopApp(root=root, cfg=cfg, video_path=video1, speed=1.0)
    try:
        app.open_video(video1)
        assert app.spots_io.add_rect(10, 10, 50, 50, 160, 120, auto_push=False) is not None
        assert len(app.state.spots) == 1

        # Changing video resets old spots, alerts user to Draw Spots, and switches on Yes
        app.pick_video()
        assert app.state.video_path == video2
        assert app.state.spots == []
        assert app.state.spot_states == {}
        assert app.state.active_section == "draw"
        assert "Draw Spots" in prompts[0][1]

        # Navbar Grafana button redirects to the history dashboard URL
        assert app.navbar.grafana_btn.cget("text") == "Open Grafana"
        app.navbar.grafana_btn.invoke()
        assert opened_urls == ["http://localhost:3000/d/smart-parking-history"]
    finally:
        app.shutdown()


def test_app_opens_fullscreen_geometry_and_sets_icon(tmp_path: Path, monkeypatch):
    from desktop_front_app.main import APP_ICON_ICO, APP_ICON_PNG, maximize_window

    assert APP_ICON_PNG.is_file()
    assert APP_ICON_ICO.is_file()

    video = _make_sample_video(tmp_path / "lot.mp4")
    cfg = VisionSettings(backend_api_url="http://offline.invalid")
    root = ctk.CTk()
    root.withdraw()
    app = ParkingDesktopApp(root=root, cfg=cfg, video_path=video, speed=1.0)
    try:
        assert app._app_icon is not None
        assert app._app_icon.width() == 512 and app._app_icon.height() == 512

        class _FakeVisibleRoot:
            def __init__(self) -> None:
                self.geometries: list[str] = []
                self.states: list[str] = []
                self.attrs: list[tuple] = []

            def winfo_screenwidth(self) -> int:
                return 1920

            def winfo_screenheight(self) -> int:
                return 1080

            def geometry(self, spec: str) -> None:
                self.geometries.append(spec)

            def state(self, val: str | None = None) -> str:
                if val is not None:
                    self.states.append(val)
                return "normal"

            def attributes(self, *args) -> None:
                self.attrs.append(args)

        fake_root = _FakeVisibleRoot()
        monkeypatch.setattr("desktop_front_app.main.sys.platform", "darwin")
        assert maximize_window(fake_root) == (1920, 1080)  # type: ignore[arg-type]
        assert fake_root.geometries == ["1920x1080+0+0"]
        assert fake_root.states == ["zoomed"]

        fake_linux = _FakeVisibleRoot()
        monkeypatch.setattr("desktop_front_app.main.sys.platform", "linux")
        assert maximize_window(fake_linux) == (1920, 1080)  # type: ignore[arg-type]
        assert fake_linux.attrs == [("-zoomed", True)]
    finally:
        app.shutdown()


def test_live_section_dpi_scaling_prevents_windows_zoom():
    from desktop_front_app.sections.live_section import compute_live_image_sizes

    # Windows 150% DPI scaling: physical card is 1800x900, CTkImage logical size must divide by 1.5
    logical, physical = compute_live_image_sizes(
        frame_width=1280,
        frame_height=720,
        card_width_px=1800,
        card_height_px=900,
        widget_scaling=1.5,
    )
    assert physical[0] <= 1800 - 16 and physical[1] <= 900 - 16
    assert round(logical[0] * 1.5) == physical[0]
    assert round(logical[1] * 1.5) == physical[1]
    assert logical[0] < 1200 and logical[1] <= 590

    # Unmapped/withdrawn widget falls back safely to 640x360 bounds
    fallback_logical, fallback_physical = compute_live_image_sizes(1280, 720, 1, 1, widget_scaling=1.5)
    assert fallback_logical == (640, 360)
    assert fallback_physical == (960, 540)
