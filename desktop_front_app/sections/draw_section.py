"""Interactive CustomTkinter canvas section for drawing spots or importing binary masks."""
from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from typing import Any

import customtkinter as ctk
import numpy as np
from PIL import ImageTk

from desktop_front_app.services.spots_io import SpotsIOService, read_first_frame
from desktop_front_app.state import AppState, bgr_to_pil_image, fit_frame_size


def compute_canvas_geometry(
    frame_width: int,
    frame_height: int,
    max_width: int = 920,
    max_height: int = 520,
) -> tuple[int, int, float]:
    """Fit frame inside preview bounds preserving aspect ratio so pointer mapping stays 1:1."""
    disp_w, disp_h = fit_frame_size(frame_width, frame_height, max_width, max_height)
    scale = min(max(1, max_width) / float(frame_width), max(1, max_height) / float(frame_height))
    return disp_w, disp_h, scale


def canvas_rect_to_frame_rect(
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    scale: float,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int]:
    """Convert scaled UI drag coordinates back to clamped source video pixel coordinates."""
    if scale <= 0:
        raise ValueError("Scale must be positive")
    x1 = max(0, min(frame_width - 1, round(start_xy[0] / scale)))
    y1 = max(0, min(frame_height - 1, round(start_xy[1] / scale)))
    x2 = max(0, min(frame_width - 1, round(end_xy[0] / scale)))
    y2 = max(0, min(frame_height - 1, round(end_xy[1] / scale)))
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


class DrawSection(ctk.CTkFrame):
    """Native Tkinter Canvas spot editor embedded inside CustomTkinter."""

    def __init__(
        self,
        master: Any,
        state: AppState,
        spots_io: SpotsIOService,
        on_pick_mask: Callable[[], None] | None = None,
        on_save_mask: Callable[[], None] | None = None,
    ) -> None:
        """Build Frame 1 canvas and spot-editing controls so users annotate spots in-app."""
        super().__init__(master, fg_color="transparent")
        self.state = state
        self.spots_io = spots_io
        self._on_pick_mask = on_pick_mask
        self._on_save_mask = on_save_mask

        self._base_frame: np.ndarray | None = None
        self._bg_photo: ImageTk.PhotoImage | None = None
        self._frame_w = 1
        self._frame_h = 1
        self._scale = 1.0
        self._drag_start: tuple[float, float] | None = None
        self._drag_rect_id: int | None = None

        toolbar = ctk.CTkFrame(self, fg_color="#ffffff", border_width=1, border_color="#cbd5e1", corner_radius=10)
        toolbar.pack(fill="x", pady=(0, 8))

        btns = ctk.CTkFrame(toolbar, fg_color="transparent")
        btns.pack(side="left", padx=10, pady=8)
        ctk.CTkButton(
            btns, text="Undo Last", width=100, fg_color="#e2e8f0", hover_color="#cbd5e1",
            text_color="#0f172a", command=self._handle_undo,
        ).pack(side="left", padx=(0, 6))
        ctk.CTkButton(
            btns, text="Clear All", width=100, fg_color="#dc2626", hover_color="#b91c1c",
            command=self._handle_clear,
        ).pack(side="left", padx=(0, 6))
        ctk.CTkButton(
            btns, text="Load Mask (.png)", width=130, command=self._handle_mask,
        ).pack(side="left", padx=(0, 6))
        self.save_mask_btn = ctk.CTkButton(
            btns, text="Save Mask (.png)", width=130, command=self._handle_save_mask,
        )
        self.save_mask_btn.pack(side="left")

        self.status_label = ctk.CTkLabel(
            toolbar,
            text="Drag on Frame 1 to draw a spot. Auto-saves locally & syncs PostgreSQL.",
            text_color="#475569",
            font=("Helvetica", 12),
        )
        self.status_label.pack(side="right", padx=12, pady=8)

        canvas_card = ctk.CTkFrame(self, fg_color="#e2e8f0", border_width=1, border_color="#cbd5e1", corner_radius=10)
        canvas_card.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(
            canvas_card, width=920, height=520, bg="#e2e8f0", highlightthickness=0, cursor="crosshair"
        )
        self.canvas.pack(expand=True, padx=10, pady=10)
        self.canvas.bind("<ButtonPress-1>", self._on_drag_start)
        self.canvas.bind("<B1-Motion>", self._on_drag_update)
        self.canvas.bind("<ButtonRelease-1>", self._on_drag_end)

    @property
    def frame_size(self) -> tuple[int, int]:
        """Return loaded source frame dimensions `(width, height)` for mask export."""
        return self._frame_w, self._frame_h

    def load_video_frame(self) -> None:
        """Load Frame 1 once onto the Canvas so interactive dragging never re-decodes video."""
        frame = read_first_frame(self.state.video_path)
        self._base_frame = frame
        self._frame_h, self._frame_w = frame.shape[:2]
        disp_w, disp_h, scale = compute_canvas_geometry(self._frame_w, self._frame_h)
        self._scale = scale

        pil_img = bgr_to_pil_image(frame, target_size=(disp_w, disp_h))
        self._bg_photo = ImageTk.PhotoImage(image=pil_img)
        self.canvas.configure(width=disp_w, height=disp_h)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self._bg_photo, tags="bg")
        self.refresh_canvas(f"Loaded {len(self.state.spots)} spot(s) on {self.state.video_path.name}")

    def refresh_canvas(self, status: str | None = None) -> None:
        """Redraw saved spot polygons as crisp vector rectangles over Frame 1."""
        self.canvas.delete("overlay")
        with self.state.lock:
            spots_copy = [dict(s) for s in self.state.spots]

        for item in spots_copy:
            xs = [pt[0] * self._scale for pt in item["polygon"]]
            ys = [pt[1] * self._scale for pt in item["polygon"]]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            self.canvas.create_rectangle(x1, y1, x2, y2, outline="#22c55e", width=2, tags="overlay")
            self.canvas.create_text(
                x1 + 3, max(8, y1 - 6), text=item["spot_id"], fill="#22c55e",
                anchor="w", font=("Helvetica", 7), tags="overlay",
            )

        if status is not None:
            self.status_label.configure(text=status)

    def _on_drag_start(self, event: tk.Event) -> None:
        """Anchor the active drag box at mouse-down so users preview exact spot boundaries."""
        if self._base_frame is None:
            return
        self._drag_start = (float(event.x), float(event.y))
        if self._drag_rect_id is not None:
            self.canvas.delete(self._drag_rect_id)
        self._drag_rect_id = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline="#f59e0b", width=2, dash=(4, 2)
        )

    def _on_drag_update(self, event: tk.Event) -> None:
        """Update the amber preview rectangle directly on the canvas with zero image copy."""
        if self._drag_start is None or self._drag_rect_id is None:
            return
        self.canvas.coords(self._drag_rect_id, self._drag_start[0], self._drag_start[1], event.x, event.y)

    def _on_drag_end(self, event: tk.Event) -> None:
        """Finalize dragged rectangle, persist to disk + DB, and redraw saved overlays."""
        if self._drag_start is None:
            return
        if self._drag_rect_id is not None:
            self.canvas.delete(self._drag_rect_id)
            self._drag_rect_id = None

        x1, y1, x2, y2 = canvas_rect_to_frame_rect(
            self._drag_start, (float(event.x), float(event.y)), self._scale, self._frame_w, self._frame_h
        )
        self._drag_start = None
        added = self.spots_io.add_rect(x1, y1, x2, y2, self._frame_w, self._frame_h, auto_push=True)
        msg = f"Added {added['spot_id']} ({len(self.state.spots)} total)" if added else "Drag a larger box (>=10px)"
        self.refresh_canvas(msg)

    def _handle_undo(self) -> None:
        """Remove most recently added spot so accidental drags are reversed in one click."""
        removed = self.spots_io.undo_last(self._frame_w, self._frame_h, auto_push=True)
        msg = f"Removed {removed['spot_id']}" if removed else "No spots to undo"
        self.refresh_canvas(msg)

    def _handle_clear(self) -> None:
        """Clear all spots on the current video so users can re-annotate cleanly from zero."""
        count = self.spots_io.clear_all(self._frame_w, self._frame_h, auto_push=True)
        self.refresh_canvas(f"Cleared {count} spot(s)" if count else "Already empty")

    def _handle_mask(self) -> None:
        """Trigger mask file picker callback to bulk-import spots from a binary PNG."""
        if self._on_pick_mask is not None:
            self._on_pick_mask()

    def _handle_save_mask(self) -> None:
        """Trigger save-mask callback to choose a folder/filename and export a binary PNG."""
        if self._on_save_mask is not None:
            self._on_save_mask()
