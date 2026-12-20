"""Admin form for the parking alert rule."""
from collections.abc import Callable
from queue import Empty, Queue
from threading import Thread

import customtkinter as ctk

from desktop_front_app.services.settings_client import (
    AlertSettings,
    SettingsClient,
    SettingsError,
)

_FIELDS = {
    "recipient_email": "Recipient email",
    "threshold_pct": "Occupancy threshold (%)",
    "hold_seconds": "Hold time (seconds)",
    "reactivation_pct": "Reactivation threshold (%)",
}


class SettingsSection(ctk.CTkFrame):
    def __init__(
        self,
        master: ctk.CTkFrame,
        client: SettingsClient,
        get_token: Callable[[], str | None],
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self._client = client
        self._get_token = get_token
        self._poll_id: str | None = None
        self._loaded = False

        card = ctk.CTkFrame(self, fg_color="#ffffff", border_color="#cbd5e1", border_width=1)
        card.pack(pady=24, padx=16)
        form = ctk.CTkFrame(card, fg_color="transparent")
        form.pack(padx=28, pady=24)

        ctk.CTkLabel(form, text="Alert settings", font=("Helvetica", 20, "bold")).pack(anchor="w")
        ctk.CTkLabel(
            form,
            text="Send an email when occupancy stays at or above the threshold.\n"
                 "The rule can trigger again after occupancy drops below the reactivation threshold.",
            justify="left", wraplength=420, text_color="#475569",
        ).pack(anchor="w", pady=(4, 12))

        self.entries: dict[str, ctk.CTkEntry] = {}
        for key, label in _FIELDS.items():
            ctk.CTkLabel(form, text=label).pack(anchor="w")
            entry = ctk.CTkEntry(form, width=420)
            entry.pack(fill="x", pady=(0, 8))
            self.entries[key] = entry

        self.status = ctk.CTkLabel(form, text="", anchor="w", justify="left", wraplength=420)
        self.status.pack(fill="x", pady=(2, 6))
        actions = ctk.CTkFrame(form, fg_color="transparent")
        actions.pack(fill="x")
        self.save_button = ctk.CTkButton(actions, text="Save settings", command=self.save)
        self.save_button.pack(side="left")
        self.reload_button = ctk.CTkButton(
            actions, text="Reload", command=self.refresh, fg_color="#e2e8f0",
            hover_color="#cbd5e1", text_color="#0f172a",
        )
        self.reload_button.pack(side="left", padx=(8, 0))
        self._update_controls()

    def refresh(self) -> None:
        token = self._get_token()
        if token and self._poll_id is None:
            self._start_request(lambda: self._client.load(token), "Loading settings…", "Settings loaded.")

    def save(self) -> None:
        token = self._get_token()
        if not token or not self._loaded or self._poll_id is not None:
            return

        email = self.entries["recipient_email"].get().strip()
        name, _, domain = email.rpartition("@")
        if not name or not domain or "@" in name or any(char.isspace() for char in email):
            self._show_status("Enter a valid recipient email address.", error=True)
            return
        try:
            rule = AlertSettings(
                recipient_email=email,
                threshold_pct=int(self.entries["threshold_pct"].get()),
                hold_seconds=int(self.entries["hold_seconds"].get()),
                reactivation_pct=int(self.entries["reactivation_pct"].get()),
            )
        except ValueError:
            self._show_status("Enter whole numbers for the thresholds and hold time.", error=True)
            return
        if rule.reactivation_pct >= rule.threshold_pct:
            self._show_status("Reactivation threshold must be lower than occupancy threshold.", error=True)
            return

        self._start_request(lambda: self._client.save(token, rule), "Saving settings…", "Settings saved.")

    def reset(self) -> None:
        """Clear the form and ignore any response from the previous sign-in."""
        if self._poll_id is not None:
            self.after_cancel(self._poll_id)
            self._poll_id = None
        self._loaded = False
        self._fill_entries()
        self._show_status("")
        self._update_controls()

    def _start_request(
        self, operation: Callable[[], AlertSettings], pending: str, success: str,
    ) -> None:
        # Only the Tk thread updates the form. Each request has its own response queue.
        results: Queue[AlertSettings | SettingsError] = Queue()

        def run() -> None:
            try:
                results.put(operation())
            except SettingsError as exc:
                results.put(exc)

        self._show_status(pending)
        self._poll_id = self.after(30, self._poll_request, results, success)
        self._update_controls()
        Thread(target=run, daemon=True).start()

    def _poll_request(self, results: Queue[AlertSettings | SettingsError], success: str) -> None:
        try:
            result = results.get_nowait()
        except Empty:
            self._poll_id = self.after(30, self._poll_request, results, success)
            return

        self._poll_id = None
        if isinstance(result, SettingsError):
            self._show_status(str(result), error=True)
        else:
            self._loaded = True
            self._fill_entries(result)
            self._show_status(success)
        self._update_controls()

    def _fill_entries(self, settings: AlertSettings | None = None) -> None:
        for key, entry in self.entries.items():
            entry.configure(state="normal")
            entry.delete(0, "end")
            if settings is not None:
                entry.insert(0, str(getattr(settings, key)))

    def _show_status(self, message: str, *, error: bool = False) -> None:
        self.status.configure(text=message, text_color="#b91c1c" if error else "#475569")

    def _update_controls(self) -> None:
        busy = self._poll_id is not None
        state = "normal" if self._loaded and not busy else "disabled"
        for entry in self.entries.values():
            entry.configure(state=state)
        self.save_button.configure(state=state)
        self.reload_button.configure(state="disabled" if busy else "normal")
