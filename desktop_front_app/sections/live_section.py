"""Live 1x video playback & occupancy monitoring section in CustomTkinter."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import customtkinter as ctk

from desktop_front_app.components import ModelControls, StatusPills
from desktop_front_app.services.playback import VideoPlaybackService
from desktop_front_app.state import AppState, bgr_to_pil_image, fit_frame_size
from vision_service.annotator import FrameAnnotator


def compute_live_image_sizes(
    frame_width: int,
    frame_height: int,
    card_width_px: int,
    card_height_px: int,
    widget_scaling: float = 1.0,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Compute `(logical_size, physical_size)` so CTkImage never double-scales on HiDPI Windows."""
    scale = max(1.0, float(widget_scaling))
    logical_max_w = max(320, round((card_width_px - 16) / scale)) if card_width_px > 32 else 640
    logical_max_h = max(180, round((card_height_px - 16) / scale)) if card_height_px > 32 else 360
    logical_size = fit_frame_size(frame_width, frame_height, logical_max_w, logical_max_h)
    physical_size = (max(1, round(logical_size[0] * scale)), max(1, round(logical_size[1] * scale)))
    return logical_size, physical_size


class LiveSection(ctk.CTkFrame):
    """CustomTkinter section rendering real-time annotated video, model controls, and occupancy pills."""

    def __init__(
        self,
        master: Any,
        state: AppState,
        on_toggle_play: Callable[[], None] | None = None,
        on_restart: Callable[[], None] | None = None,
        on_speed_change: Callable[[str], None] | None = None,
        on_auto_restart_toggle: Callable[[bool], None] | None = None,
        on_mqtt_toggle: Callable[[bool], None] | None = None,
    ) -> None:
        """Assemble playback controls, occupancy pills, and native video display into one view."""
        super().__init__(master, fg_color="transparent")
        self.state = state
        self.annotator = FrameAnnotator()
        self._current_image: ctk.CTkImage | None = None

        self.controls = ModelControls(
            self,
            model_label=state.model_label,
            speed_label=state.speed_label,
            playing=state.playing,
            auto_restart=state.auto_restart,
            mqtt_enabled=state.mqtt_enabled,
            on_toggle_play=on_toggle_play,
            on_restart=on_restart,
            on_speed_change=on_speed_change,
            on_auto_restart_toggle=on_auto_restart_toggle,
            on_mqtt_toggle=on_mqtt_toggle,
        )
        self.controls.pack(fill="x", pady=(0, 6))

        self.pills = StatusPills(self)
        self.pills.pack(fill="x", pady=(0, 8))

        self.video_card = ctk.CTkFrame(self, fg_color="#e2e8f0", border_width=1, border_color="#cbd5e1", corner_radius=10)
        self.video_card.pack(fill="both", expand=True)

        self.video_label = ctk.CTkLabel(self.video_card, text="", fg_color="#e2e8f0")
        self.video_label.pack(fill="both", expand=True, padx=8, pady=8)

    def render_next_frame(self, playback: VideoPlaybackService) -> float:
        """Advance playback by one 1x wall-clock tick and refresh widgets only when a frame is due."""
        frame, vsec, wait_sec = playback.next_frame_if_due()
        if frame is None:
            if not self.state.playing:
                self.controls.set_playing(False)
            return wait_sec

        with self.state.lock:
            zones = self.state.spot_zones()
            states = dict(self.state.spot_states)
            dets = self.state.detections
            speed = self.state.speed_label
            mqtt_active = self.state.mqtt_enabled and self.state.mqtt_connected
            status_text = self.state.status_text
            model_label = self.state.model_label

        self.controls.set_model_label(model_label)
        annotated = self.annotator.annotate(frame, zones, states, dets)
        total, occ, vac, rate = self.state.summary(zones=zones)

        fh, fw = annotated.shape[:2]
        scaling = float(self._get_widget_scaling()) if hasattr(self, "_get_widget_scaling") else 1.0
        logical_size, physical_size = compute_live_image_sizes(
            fw,
            fh,
            self.video_card.winfo_width(),
            self.video_card.winfo_height(),
            widget_scaling=scaling,
        )

        pil_img = bgr_to_pil_image(annotated, target_size=physical_size)
        self._current_image = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=logical_size)
        self.video_label.configure(image=self._current_image)
        self.pills.update_stats(
            total=total,
            occupied=occ,
            vacant=vac,
            rate=rate,
            video_time_sec=vsec,
            speed_label=speed,
            mqtt_active=mqtt_active,
            status_text=status_text,
        )
        return wait_sec
