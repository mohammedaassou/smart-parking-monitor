"""Top navigation for drawing spots, viewing occupancy, and editing alert settings."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import customtkinter as ctk

from desktop_front_app.state import SectionName

_SECTION_LABELS: dict[SectionName, str] = {
    "draw": "Draw Spots",
    "live": "Live Occupancy",
    "settings": "Settings",
}
_LABEL_TO_SECTION: dict[str, SectionName] = {v: k for k, v in _SECTION_LABELS.items()}


class Navbar(ctk.CTkFrame):
    """Header bar with app branding, section tabs, and the video picker."""

    def __init__(
        self,
        master: Any,
        active_section: SectionName = "live",
        video_name: str = "sample.mp4",
        on_section_change: Callable[[SectionName], None] | None = None,
        on_open_video: Callable[[], None] | None = None,
        on_open_grafana: Callable[[], None] | None = None,
        on_logout: Callable[[], None] | None = None,
    ) -> None:
        """Assemble top tabs and video selector so operators navigate Draw and Live views cleanly."""
        super().__init__(master, fg_color="#ffffff", border_width=1, border_color="#cbd5e1", corner_radius=10)
        self._on_section_change = on_section_change

        brand = ctk.CTkFrame(self, fg_color="transparent")
        brand.pack(side="left", padx=12, pady=8)
        ctk.CTkLabel(
            brand, text="P", width=26, height=26, corner_radius=6, fg_color="#16a34a",
            text_color="#ffffff", font=("Helvetica", 14, "bold"),
        ).pack(side="left", padx=(0, 8))
        ctk.CTkLabel(
            brand, text="Smart Parking", font=("Helvetica", 17, "bold"), text_color="#0f172a",
        ).pack(side="left")

        self.video_chip = ctk.CTkLabel(
            brand, text=video_name, fg_color="#e2e8f0", text_color="#0f172a",
            corner_radius=6, padx=10, pady=4, font=("Helvetica", 12),
        )
        self.video_chip.pack(side="left", padx=(10, 0))

        self.section_tabs = ctk.CTkSegmentedButton(
            self,
            values=list(_SECTION_LABELS.values()),
            command=self._handle_tab_change,
        )
        self.section_tabs.set(_SECTION_LABELS[active_section])
        self.section_tabs.pack(side="left", expand=True, padx=12, pady=8)

        right = ctk.CTkFrame(self, fg_color="transparent")
        right.pack(side="right", padx=12, pady=8)

        self.user_chip = ctk.CTkLabel(
            right, text="", fg_color="#f1f5f9", text_color="#334155",
            corner_radius=6, padx=10, pady=4, font=("Helvetica", 12),
        )
        self.user_chip.pack(side="left", padx=(0, 8))

        self.open_video_btn = ctk.CTkButton(
            right, text="Open Video (.mp4)", width=140,
            command=on_open_video,
        )
        self.open_video_btn.pack(side="left", padx=(0, 8))

        self.grafana_btn = ctk.CTkButton(
            right, text="Open Grafana", width=115, fg_color="#0284c7", hover_color="#0369a1",
            command=on_open_grafana,
        )
        self.grafana_btn.pack(side="left", padx=(0, 8))

        self.logout_btn = ctk.CTkButton(
            right, text="Logout", width=78, fg_color="#e2e8f0", hover_color="#cbd5e1",
            text_color="#0f172a", command=on_logout,
        )
        self.logout_btn.pack(side="left")

    def _handle_tab_change(self, label: str) -> None:
        """Notify the app controller when switching tabs so inactive playback can yield CPU."""
        if self._on_section_change and label in _LABEL_TO_SECTION:
            self._on_section_change(_LABEL_TO_SECTION[label])

    def set_video_name(self, video_name: str) -> None:
        """Keep the active MP4 filename visible so operators know which camera/lot is live."""
        self.video_chip.configure(text=video_name)

    def set_section(self, section: SectionName) -> None:
        """Sync the segmented button highlight when section changes programmatically."""
        self.section_tabs.set(_SECTION_LABELS[section])

    def set_user(self, username: str | None) -> None:
        """Display active admin identity so operators know whose session is unlocked."""
        self.user_chip.configure(text=f"@{username}" if username else "")
