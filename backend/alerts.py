import logging
from datetime import datetime, timezone
from typing import Protocol

import resend
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.live_state import LiveStateStore
from backend.models import AlertEvent, AlertRule

logger = logging.getLogger(__name__)


class EmailSender(Protocol):
    def send_threshold_alert(self, recipient: str, occupancy_pct: float, threshold_pct: int) -> str: ...


class ResendNotifier:
    """Sends threshold alert emails via Resend API (R5, R11)."""

    def __init__(self, api_key: str, from_email: str) -> None:
        self.api_key = api_key
        self.from_email = from_email

    def send_threshold_alert(self, recipient: str, occupancy_pct: float, threshold_pct: int) -> str:
        if not self.api_key or self.api_key.startswith("re_xxx"):
            logger.info(
                "[Resend dry-run] Would email %s: parking occupancy %.1f%% >= %d%%",
                recipient,
                occupancy_pct,
                threshold_pct,
            )
            return "dry_run"

        resend.api_key = self.api_key
        resend.Emails.send(
            {
                "from": self.from_email,
                "to": [recipient],
                "subject": f"[Smart Parking] Capacity alert: {occupancy_pct:.1f}% occupied",
                "html": (
                    f"<p><strong>Smart Parking Alert</strong></p>"
                    f"<p>Occupancy reached <strong>{occupancy_pct:.1f}%</strong> "
                    f"(configured threshold: {threshold_pct}%).</p>"
                ),
            }
        )
        return "sent"


class AlertEngine:
    """Evaluates occupancy thresholds with hysteresis and unknown-state safety (R5, R9, R11)."""

    def __init__(
        self,
        store: LiveStateStore,
        notifier: EmailSender | None = None,
    ) -> None:
        self.store = store
        if notifier is None:
            settings = get_settings()
            notifier = ResendNotifier(settings.resend_api_key, settings.alert_from_email)
        self.notifier = notifier
        self._exceeded_since: dict[int, float] = {}

    def evaluate(
        self,
        db: Session,
        rule: AlertRule,
        status_snapshot: dict,
        now_monotonic: float | None = None,
    ) -> bool:
        """Evaluate alert rule against current snapshot. Returns True if an alert fired."""
        if not status_snapshot.get("rate_available") or status_snapshot.get("occupancy_pct") is None:
            # Never fire rate-based alerts when any spot is unknown (R9)
            self._exceeded_since.pop(rule.id, None)
            return False

        pct = float(status_snapshot["occupancy_pct"])
        now_ts = now_monotonic if now_monotonic is not None else datetime.now(timezone.utc).timestamp()

        # Re-arm only when occupancy drops below reactivation threshold (R5, R11)
        if not rule.is_armed:
            if pct < rule.reactivation_pct:
                rule.is_armed = True
                self._exceeded_since.pop(rule.id, None)
                db.commit()
            return False

        if pct < rule.threshold_pct:
            self._exceeded_since.pop(rule.id, None)
            return False

        since = self._exceeded_since.setdefault(rule.id, now_ts)
        if (now_ts - since) < rule.hold_seconds:
            return False

        # Trigger once per episode
        rule.is_armed = False
        self._exceeded_since.pop(rule.id, None)

        email_status = "failed"
        try:
            email_status = self.notifier.send_threshold_alert(
                rule.recipient_email, pct, rule.threshold_pct
            )
        except Exception as exc:
            logger.exception("Failed sending Resend email: %s", exc)

        triggered_at = datetime.now(timezone.utc)
        db.add(
            AlertEvent(
                rule_id=rule.id,
                occupancy_pct=pct,
                channel="resend",
                status=email_status,
                triggered_at=triggered_at,
            )
        )
        db.add(
            AlertEvent(
                rule_id=rule.id,
                occupancy_pct=pct,
                channel="in_app",
                status="delivered",
                triggered_at=triggered_at,
            )
        )
        db.commit()

        self.store.add_in_app_alert(
            {
                "message": f"Occupancy reached {pct:.1f}% (threshold {rule.threshold_pct}%)",
                "occupancy_pct": pct,
                "threshold_pct": rule.threshold_pct,
                "email_status": email_status,
                "triggered_at": triggered_at.isoformat(),
            }
        )
        return True
