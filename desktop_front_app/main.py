"""Main CustomTkinter entry point for the desktop parking workspace."""
from __future__ import annotations

import argparse
import sys
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
from PIL import Image, ImageTk

from desktop_front_app.components import Navbar
from desktop_front_app.sections import (
    DrawSection,
    LiveSection,
    LoginSection,
    SettingsSection,
)
from desktop_front_app.services.auth_client import AuthSession
from desktop_front_app.services.inference import LiveInferenceService
from desktop_front_app.services.playback import VideoPlaybackService, parse_speed_label
from desktop_front_app.services.settings_client import SettingsClient
from desktop_front_app.services.spots_io import SpotsIOService
from desktop_front_app.state import AppState, SectionName
from vision_service.config import VisionSettings, get_vision_settings

GRAFANA_DASHBOARD_URL = "http://localhost:3000/d/smart-parking-history"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
APP_ICON_PNG = ASSETS_DIR / "app_icon.png"
APP_ICON_ICO = ASSETS_DIR / "app_icon.ico"


def apply_app_icon(
    root: ctk.CTk,
    png_path: Path = APP_ICON_PNG,
    ico_path: Path = APP_ICON_ICO,
) -> ImageTk.PhotoImage | None:
    """Attach the Smart Parking icon to the window title bar and OS dock/taskbar."""
    photo: ImageTk.PhotoImage | None = None
    if png_path.is_file():
        with Image.open(png_path) as icon_img:
            photo = ImageTk.PhotoImage(icon_img.copy(), master=root)
        try:
            root.iconphoto(True, photo)
        except tk.TclError:
            pass
    if sys.platform.startswith("win") and ico_path.is_file():
        root.after(200, lambda: root.wm_iconbitmap(str(ico_path)))
    return photo


def maximize_window(root: ctk.CTk) -> tuple[int, int]:
    """Open the desktop monitor at full screen size on startup while keeping OS dialogs usable."""
    sw = max(1180, int(root.winfo_screenwidth()))
    sh = max(790, int(root.winfo_screenheight()))
    root.geometry(f"{sw}x{sh}+0+0")
    try:
        is_withdrawn = root.state() == "withdrawn"
    except tk.TclError:
        is_withdrawn = False
    if not is_withdrawn:
        try:
            if sys.platform == "darwin" or sys.platform.startswith("win"):
                root.state("zoomed")
            else:
                root.attributes("-zoomed", True)
        except tk.TclError:
            pass
    return sw, sh


class ParkingDesktopApp:
    """Coordinates CustomTkinter sections with 1x playback, spot persistence, and YOLO inference."""

    def __init__(
        self,
        root: ctk.CTk,
        cfg: VisionSettings,
        video_path: Path,
        speed: float = 1.0,
    ) -> None:
        """Build layout, services, and event callbacks without starting background threads yet."""
        speed_label = f"{max(0.1, float(speed)):g}x"
        self.root = root
        self.cfg = cfg
        self.state = AppState(video_path=video_path, speed_label=speed_label)
        self.spots_io = SpotsIOService(cfg, self.state)
        self.playback = VideoPlaybackService(self.state)
        self.inference = LiveInferenceService(cfg, self.state)
        self._closing = False
        self._authenticated = False

        self.root.title("Smart Parking — Desktop Monitor (CustomTkinter)")
        self._app_icon = apply_app_icon(self.root)
        self.root.minsize(1024, 680)
        maximize_window(self.root)
        self.root.configure(fg_color="#f1f5f9")

        self.login_section = LoginSection(
            self.root,
            backend_url=cfg.backend_api_url,
            on_login_success=self._handle_login_success,
        )
        self.login_section.pack(fill="both", expand=True, padx=12, pady=12)

        self.workspace = ctk.CTkFrame(self.root, fg_color="transparent")

        self.navbar = Navbar(
            self.workspace,
            active_section="live",
            video_name=video_path.name,
            on_section_change=self.switch_section,
            on_open_video=self.pick_video,
            on_open_grafana=self.open_grafana,
            on_logout=self.logout,
        )
        self.navbar.pack(fill="x", pady=(0, 8))

        self.body = ctk.CTkFrame(self.workspace, fg_color="transparent")
        self.body.pack(fill="both", expand=True)

        self.draw_section = DrawSection(
            self.body,
            self.state,
            self.spots_io,
            on_pick_mask=self.pick_mask,
            on_save_mask=self.save_mask,
        )
        self.live_section = LiveSection(
            self.body,
            self.state,
            on_toggle_play=self.toggle_play,
            on_restart=self.restart_video,
            on_speed_change=self.change_speed,
            on_auto_restart_toggle=self.toggle_auto_restart,
            on_mqtt_toggle=self.toggle_mqtt,
        )
        self.settings_section = SettingsSection(
            self.body, SettingsClient(cfg.backend_api_url), lambda: self.state.auth_token,
        )
        self.controls = self.live_section.controls
        self.pills = self.live_section.pills
        self.live_section.pack(fill="both", expand=True)

        self.root.protocol("WM_DELETE_WINDOW", self.shutdown)

    def _handle_login_success(self, session: AuthSession) -> None:
        """Store admin JWT session, reveal the workspace, and start video + AI inference."""
        with self.state.lock:
            self.state.auth_token = session.access_token
            self.state.logged_in_user = session.username
            self.state.logged_in_role = session.role
        self._authenticated = True
        self.navbar.set_user(session.username)
        self.login_section.pack_forget()
        self.workspace.pack(fill="both", expand=True, padx=12, pady=12)
        self.start()

    def logout(self) -> None:
        """Stop playback/inference, clear JWT session, and lock the app back on LoginSection."""
        self._authenticated = False
        self.inference.stop()
        self.playback.close()
        with self.state.lock:
            self.state.auth_token = None
            self.state.logged_in_user = None
            self.state.logged_in_role = None
        self.settings_section.reset()
        if self.state.active_section == "settings":
            self.switch_section("live")
        self.navbar.set_user(None)
        self.workspace.pack_forget()
        self.login_section.clear_sensitive_fields()
        self.login_section.pack(fill="both", expand=True, padx=12, pady=12)

    def start(self) -> None:
        """Open video, connect MQTT/YOLO inference, and schedule the main-thread 1x playback timer."""
        self.open_video(self.state.video_path)
        self.inference.connect_mqtt()
        self.inference.load_champion_async()
        self.inference.start()
        self._schedule_tick()

    def switch_section(self, section: SectionName) -> None:
        """Show the selected section without restarting inference."""
        if section == "settings" and not self._authenticated:
            return
        self.state.active_section = section
        self.navbar.set_section(section)
        sections = {"draw": self.draw_section, "live": self.live_section, "settings": self.settings_section}
        for view in sections.values():
            view.pack_forget()
        sections[section].pack(fill="both", expand=True)

        if section == "draw":
            self.draw_section.load_video_frame()
        elif section == "settings":
            self.settings_section.refresh()
        else:
            self.playback.reset_clock(self.state.video_time_sec)

    def open_grafana(self) -> None:
        """Open the Grafana history dashboard in the user's default web browser."""
        webbrowser.open(GRAFANA_DASHBOARD_URL)

    def open_video(self, video_path: Path, reset_spots: bool = False) -> None:
        """Open a video file, optionally clearing prior spots, and align Draw and Live sections."""
        if reset_spots:
            self.spots_io.reset_spots()
            status_msg = f"Loaded {video_path.name} — go to Draw Spots to set new spots."
            with self.state.lock:
                self.state.status_text = status_msg
                speed_label = self.state.speed_label
                mqtt_active = self.state.mqtt_enabled and self.state.mqtt_connected
        else:
            self.spots_io.load_for_video(video_path)
            status_msg = None

        self.playback.open_video(video_path)
        self.navbar.set_video_name(video_path.name)
        if reset_spots:
            self.pills.update_stats(
                total=0, occupied=0, vacant=0, rate="No spots",
                video_time_sec=0.0, speed_label=speed_label,
                mqtt_active=mqtt_active, status_text=status_msg,
            )
        if self.state.active_section == "draw":
            self.draw_section.load_video_frame()
            if status_msg is not None:
                self.draw_section.refresh_canvas(status_msg)

    def pick_video(self) -> None:
        """Open native OS file dialog, reset old spots on video change, and prompt for new spots."""
        selected = filedialog.askopenfilename(
            title="Select Parking Video",
            initialdir=str(self.state.video_path.parent),
            filetypes=[("MP4 Videos", "*.mp4"), ("All files", "*.*")],
        )
        if selected:
            new_path = Path(selected)
            self.open_video(new_path, reset_spots=True)
            if messagebox.askyesno(
                "Video Changed — Assign New Spots",
                f"Loaded '{new_path.name}' and reset the previous parking spots.\n\n"
                "Please go to Draw Spots to draw or load a mask for the new spots.\n\n"
                "Open Draw Spots now?",
            ):
                self.switch_section("draw")

    def pick_mask(self) -> None:
        """Import a binary PNG spot mask so pre-made masks sync to disk and PostgreSQL in one click."""
        selected = filedialog.askopenfilename(
            title="Select Binary Mask PNG",
            initialdir=str(self.state.video_path.parent),
            filetypes=[("Images", "*.png *.jpg *.jpeg")],
        )
        if selected:
            imported, synced = self.spots_io.import_mask(Path(selected), auto_push=True)
            self.draw_section.refresh_canvas(f"Imported {len(imported)} spot(s) (DB synced={synced})")

    def save_mask(self) -> None:
        """Open native save dialog so users pick a destination folder and export spots as mask PNG."""
        with self.state.lock:
            has_spots = bool(self.state.spots)
        if not has_spots:
            self.draw_section.refresh_canvas("Draw or load at least one spot before saving mask")
            return
        frame_w, frame_h = self.draw_section.frame_size
        if frame_w <= 1 or frame_h <= 1:
            self.draw_section.refresh_canvas("Load a video frame before saving mask")
            return
        selected = filedialog.asksaveasfilename(
            title="Save Spot Mask Image",
            initialdir=str(self.state.video_path.parent),
            initialfile="mask.png",
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("All files", "*.*")],
        )
        if selected:
            saved_path = self.spots_io.export_mask_image(Path(selected), frame_w, frame_h)
            self.draw_section.refresh_canvas(f"Saved mask image to {saved_path}")

    def toggle_play(self) -> None:
        """Pause or resume 1x playback while keeping the Play/Pause button synchronized."""
        new_playing = not self.state.playing
        self.playback.set_playing(new_playing)
        self.controls.set_playing(new_playing)

    def restart_video(self) -> None:
        """Jump video back to t=0s so demos can be replayed cleanly after model switches."""
        self.playback.restart()

    def change_speed(self, speed_label: str) -> None:
        """Update playback multiplier immediately without causing a timestamp jump."""
        self.playback.set_speed(speed_label)

    def toggle_auto_restart(self, enabled: bool) -> None:
        """Enable or disable automatic looping when playback reaches the end of the video."""
        with self.state.lock:
            self.state.auto_restart = enabled

    def toggle_mqtt(self, enabled: bool) -> None:
        """Enable or mute MQTT publishing so users can test models without polluting Grafana."""
        with self.state.lock:
            self.state.mqtt_enabled = enabled

    def _schedule_tick(self) -> None:
        """Drive smooth main-thread UI frame updates while authenticated until shutdown or logout."""
        if self._closing or not self._authenticated:
            return
        if self.state.active_section == "live":
            wait_sec = self.live_section.render_next_frame(self.playback)
        else:
            wait_sec = 0.05
        delay_ms = max(1, min(50, int(wait_sec * 1000)))
        self.root.after(delay_ms, self._schedule_tick)

    def shutdown(self) -> None:
        """Release camera handle, inference thread, MQTT client, and window cleanly on exit."""
        self._closing = True
        self.inference.stop()
        self.playback.close()
        self.root.destroy()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options so users can launch directly onto any test MP4 and speed."""
    parser = argparse.ArgumentParser(description="Smart Parking Desktop Monitor (CustomTkinter)")
    parser.add_argument("--video", default="data/videos/default/sample.mp4", help="Initial MP4 video path")
    parser.add_argument("--speed", type=parse_speed_label, default=1.0, help="Playback speed (e.g. 1x, 2x)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Bootstrap CustomTkinter theme, controller, and native desktop event loop."""
    args = parse_args(argv)
    ctk.set_appearance_mode("light")
    ctk.set_default_color_theme("blue")

    root = ctk.CTk()
    ParkingDesktopApp(root=root, cfg=get_vision_settings(), video_path=Path(args.video), speed=args.speed)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
