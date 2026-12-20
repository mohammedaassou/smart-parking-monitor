"""Reusable occupancy summary pills and MQTT/model latency status bar."""
from __future__ import annotations

from typing import Any

import customtkinter as ctk


def _make_pill(
    master: Any, text: str, fg_color: str, text_color: str = "#ffffff"
) -> ctk.CTkLabel:
    """Create a uniform badge label so status counters stay visually consistent."""
    pill = ctk.CTkLabel(
        master,
        text=text,
        fg_color=fg_color,
        text_color=text_color,
        corner_radius=8,
        padx=11,
        pady=5,
        font=("Helvetica", 12, "bold"),
    )
    pill.pack(side="left", padx=(0, 6))
    return pill


class StatusPills(ctk.CTkFrame):
    """Displays live spot counts, occupancy rate, video timestamp, MQTT status, and model latency."""

    def __init__(self, master: Any) -> None:
        """Build persistent badge widgets once so live 30 FPS frames update text without flicker."""
        super().__init__(master, fg_color="#ffffff", border_width=1, border_color="#cbd5e1", corner_radius=8)

        left = ctk.CTkFrame(self, fg_color="transparent")
        left.pack(side="left", padx=8, pady=6)

        self.total_label = _make_pill(left, "Spots: 0", "#e2e8f0", "#0f172a")
        self.occ_label = _make_pill(left, "Occupied: 0", "#dc2626")
        self.vac_label = _make_pill(left, "Free: 0", "#16a34a")
        self.rate_label = _make_pill(left, "Rate: No spots", "#475569")
        self.time_label = _make_pill(left, "t=0.0s (1x)", "#e2e8f0", "#0f172a")
        self.mqtt_label = _make_pill(left, "MQTT: Off", "#e2e8f0", "#0f172a")

        self.status_label = ctk.CTkLabel(
            self, text="Ready", text_color="#475569", font=("Helvetica", 12),
        )
        self.status_label.pack(side="right", padx=12, pady=6)

    def update_stats(
        self,
        total: int,
        occupied: int,
        vacant: int,
        rate: str,
        video_time_sec: float,
        speed_label: str = "1x",
        mqtt_active: bool = False,
        status_text: str | None = None,
    ) -> None:
        """Refresh occupancy counters and telemetry in place without rebuilding UI layouts."""
        self.total_label.configure(text=f"Spots: {total}")
        self.occ_label.configure(text=f"Occupied: {occupied}")
        self.vac_label.configure(text=f"Free: {vacant}")
        self.rate_label.configure(text=f"Rate: {rate}")
        self.time_label.configure(text=f"t={video_time_sec:.1f}s ({speed_label})")
        self.mqtt_label.configure(
            text="MQTT: Live" if mqtt_active else "MQTT: Off",
            fg_color="#0284c7" if mqtt_active else "#e2e8f0",
            text_color="#ffffff" if mqtt_active else "#0f172a",
        )
        if status_text is not None:
            self.status_label.configure(text=status_text)
