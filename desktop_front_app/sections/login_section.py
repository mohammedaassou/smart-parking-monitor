"""Admin authentication gate screen shown before entering the live parking workspace."""
from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from typing import Any

import customtkinter as ctk

from desktop_front_app.services.auth_client import AuthError, AuthSession, login_admin


class LoginSection(ctk.CTkFrame):
    """Centered light-theme login card blocking access until FastAPI `/auth/login` succeeds."""

    def __init__(
        self,
        master: Any,
        backend_url: str,
        on_login_success: Callable[[AuthSession], None],
    ) -> None:
        """Render username/password inputs and submit logic so only authenticated admins enter."""
        super().__init__(master, fg_color="transparent")
        self._backend_url = backend_url
        self._on_login_success = on_login_success
        self._auth_queue: queue.Queue[tuple[str, AuthSession | str]] = queue.Queue()
        self._submitting = False

        card = ctk.CTkFrame(
            self, width=420, fg_color="#ffffff", border_width=1, border_color="#cbd5e1", corner_radius=14
        )
        card.place(relx=0.5, rely=0.5, anchor="center")

        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(padx=32, pady=28)

        ctk.CTkLabel(
            inner, text="P", width=44, height=44, corner_radius=10, fg_color="#16a34a",
            text_color="#ffffff", font=("Helvetica", 22, "bold"),
        ).pack(pady=(0, 12))

        ctk.CTkLabel(
            inner, text="Smart Parking Admin", font=("Helvetica", 20, "bold"), text_color="#0f172a",
        ).pack()
        ctk.CTkLabel(
            inner,
            text="Sign in with your PostgreSQL admin credentials",
            font=("Helvetica", 12),
            text_color="#475569",
        ).pack(pady=(4, 18))

        ctk.CTkLabel(inner, text="Username", anchor="w", text_color="#334155", font=("Helvetica", 12, "bold")).pack(
            fill="x"
        )
        self.username_entry = ctk.CTkEntry(
            inner, width=320, height=38, placeholder_text="admin",
        )
        self.username_entry.pack(pady=(4, 12))
        self.username_entry.bind("<Return>", lambda _e: self.password_entry.focus_set())

        ctk.CTkLabel(inner, text="Password", anchor="w", text_color="#334155", font=("Helvetica", 12, "bold")).pack(
            fill="x"
        )
        self.password_entry = ctk.CTkEntry(
            inner, width=320, height=38, show="*", placeholder_text="Enter password",
        )
        self.password_entry.pack(pady=(4, 10))
        self.password_entry.bind("<Return>", lambda _e: self.submit())

        self.error_label = ctk.CTkLabel(
            inner, text="", text_color="#dc2626", font=("Helvetica", 12), wraplength=320,
        )
        self.error_label.pack(pady=(0, 10))

        self.login_btn = ctk.CTkButton(
            inner, text="Sign In", width=320, height=40, font=("Helvetica", 14, "bold"),
            command=self.submit,
        )
        self.login_btn.pack()

    def clear_sensitive_fields(self) -> None:
        """Erase password and error banner cleanly when locking back out on Logout."""
        self._submitting = False
        self.password_entry.delete(0, "end")
        self.error_label.configure(text="")
        self.login_btn.configure(state="normal", text="Sign In")

    def submit(self) -> None:
        """Verify credentials on a worker thread and poll results on the main Tk thread."""
        if self._submitting:
            return
        self._submitting = True
        username = self.username_entry.get().strip()
        password = self.password_entry.get()
        self.error_label.configure(text="")
        self.login_btn.configure(state="disabled", text="Signing in...")

        def _authenticate() -> None:
            """Call FastAPI `/auth/login` and enqueue result without touching Tk from a worker thread."""
            try:
                session = login_admin(self._backend_url, username, password)
                self._auth_queue.put(("ok", session))
            except (AuthError, OSError, ValueError) as exc:
                self._auth_queue.put(("err", str(exc)))

        threading.Thread(target=_authenticate, daemon=True).start()
        self.after(30, self._poll_auth_result)

    def _poll_auth_result(self) -> None:
        """Drain auth queue strictly on the main Tk thread so macOS UI callbacks never stall."""
        try:
            kind, payload = self._auth_queue.get_nowait()
        except queue.Empty:
            if self._submitting:
                self.after(30, self._poll_auth_result)
            return

        self._submitting = False
        if kind == "ok" and isinstance(payload, AuthSession):
            self._finish_success(payload)
        else:
            self._finish_error(str(payload))

    def _finish_success(self, session: AuthSession) -> None:
        """Reset loading button state and unlock the desktop workspace."""
        self.login_btn.configure(state="normal", text="Sign In")
        self._on_login_success(session)

    def _finish_error(self, message: str) -> None:
        """Display the exact authentication failure while keeping the app locked."""
        self.error_label.configure(text=message)
        self.login_btn.configure(state="normal", text="Sign In")
