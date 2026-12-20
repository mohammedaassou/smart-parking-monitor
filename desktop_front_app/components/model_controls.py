"""Reusable playback, 1x speed, read-only MLflow model badge, and MQTT sync toolbar."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import customtkinter as ctk

SPEED_OPTIONS = ["0.5x", "1x", "1.5x", "2x"]


class ModelControls(ctk.CTkFrame):
    """Toolbar controlling Play/Pause, Restart, playback speed, auto-restart, and MQTT."""

    def __init__(
        self,
        master: Any,
        model_label: str = "MLflow @champion",
        speed_label: str = "1x",
        playing: bool = True,
        auto_restart: bool = True,
        mqtt_enabled: bool = True,
        on_toggle_play: Callable[[], None] | None = None,
        on_restart: Callable[[], None] | None = None,
        on_speed_change: Callable[[str], None] | None = None,
        on_auto_restart_toggle: Callable[[bool], None] | None = None,
        on_mqtt_toggle: Callable[[bool], None] | None = None,
    ) -> None:
        """Wire playback buttons, read-only model badge, and switches into one CustomTkinter bar."""
        super().__init__(master, fg_color="#ffffff", border_width=1, border_color="#cbd5e1", corner_radius=10)

        self._on_speed_change = on_speed_change
        self._on_auto_restart_toggle = on_auto_restart_toggle
        self._on_mqtt_toggle = on_mqtt_toggle

        left = ctk.CTkFrame(self, fg_color="transparent")
        left.pack(side="left", padx=10, pady=8)

        self.play_btn = ctk.CTkButton(
            left, text="Pause" if playing else "Play", width=86, command=on_toggle_play,
        )
        self.play_btn.pack(side="left", padx=(0, 6))

        self.restart_btn = ctk.CTkButton(
            left, text="Restart", width=82, fg_color="#e2e8f0", hover_color="#cbd5e1",
            text_color="#0f172a", command=on_restart,
        )
        self.restart_btn.pack(side="left", padx=(0, 10))

        self.speed_selector = ctk.CTkSegmentedButton(
            left, values=SPEED_OPTIONS, command=self._handle_speed_select,
        )
        self.speed_selector.set(speed_label if speed_label in SPEED_OPTIONS else "1x")
        self.speed_selector.pack(side="left", padx=(0, 10))

        self.auto_restart_switch = ctk.CTkSwitch(
            left, text="Auto-Restart", command=self._handle_auto_restart_change,
        )
        if auto_restart:
            self.auto_restart_switch.select()
        self.auto_restart_switch.pack(side="left")

        right = ctk.CTkFrame(self, fg_color="transparent")
        right.pack(side="right", padx=10, pady=8)

        self.model_badge = ctk.CTkLabel(
            right,
            text=f"Model: {model_label}",
            fg_color="#eff6ff",
            text_color="#1d4ed8",
            corner_radius=8,
            padx=10,
            pady=4,
            font=("Helvetica", 12, "bold"),
        )
        self.model_badge.pack(side="left", padx=(0, 12))

        self.mqtt_switch = ctk.CTkSwitch(
            right, text="Sync MQTT -> Grafana", command=self._handle_mqtt_change,
        )
        if mqtt_enabled:
            self.mqtt_switch.select()
        self.mqtt_switch.pack(side="left")

    def _handle_speed_select(self, value: str) -> None:
        """Forward speed change so video playback stays re-anchored at the user's chosen rate."""
        if self._on_speed_change and value:
            self._on_speed_change(value)

    def _handle_auto_restart_change(self) -> None:
        """Enable or disable automatic looping when playback reaches the end of the video."""
        if self._on_auto_restart_toggle:
            self._on_auto_restart_toggle(bool(self.auto_restart_switch.get()))

    def _handle_mqtt_change(self) -> None:
        """Toggle Grafana/PostgreSQL telemetry so users can inspect predictions offline safely."""
        if self._on_mqtt_toggle:
            self._on_mqtt_toggle(bool(self.mqtt_switch.get()))

    def set_playing(self, playing: bool) -> None:
        """Mirror play/pause state on the button text so controls stay accurate."""
        self.play_btn.configure(text="Pause" if playing else "Play")

    def set_model_label(self, model_label: str) -> None:
        """Update the read-only badge to show the loaded MLflow `@champion` or fallback model."""
        expected = f"Model: {model_label}"
        if self.model_badge.cget("text") != expected:
            self.model_badge.configure(text=expected)
