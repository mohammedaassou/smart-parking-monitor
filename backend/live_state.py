import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
import threading
from typing import Any


@dataclass(slots=True)
class LiveSpotSnapshot:
    spot_id: str
    state: str
    confidence: float | None
    video_time_sec: float | None
    observed_at: str


class LiveStateStore:
    """Thread-safe in-memory state for live UI, MJPEG frame relay, and SSE fan-out."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._spots: dict[str, LiveSpotSnapshot] = {}
        self._latest_frame_jpeg: bytes | None = None
        self._latest_frame_at: datetime | None = None
        self._alerts: list[dict[str, Any]] = []
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = set()

    def set_configured_spots(self, spot_ids: list[str]) -> None:
        with self._lock:
            now_iso = datetime.now(timezone.utc).isoformat()
            new_map: dict[str, LiveSpotSnapshot] = {}
            for sid in spot_ids:
                if sid in self._spots:
                    new_map[sid] = self._spots[sid]
                else:
                    new_map[sid] = LiveSpotSnapshot(
                        spot_id=sid,
                        state="unknown",
                        confidence=None,
                        video_time_sec=None,
                        observed_at=now_iso,
                    )
            self._spots = new_map

    def update_observation(
        self,
        spot_id: str,
        state: str,
        confidence: float | None,
        video_time_sec: float | None,
        observed_at: str,
    ) -> dict[str, Any]:
        with self._lock:
            self._spots[spot_id] = LiveSpotSnapshot(
                spot_id=spot_id,
                state=state,
                confidence=confidence,
                video_time_sec=video_time_sec,
                observed_at=observed_at,
            )
            snapshot = self._build_status_locked()
        self._broadcast({"type": "status", "data": snapshot})
        return snapshot

    def add_in_app_alert(self, alert_payload: dict[str, Any]) -> None:
        with self._lock:
            self._alerts.insert(0, alert_payload)
            self._alerts = self._alerts[:20]
        self._broadcast({"type": "alert", "data": alert_payload})

    def update_frame(self, jpeg_bytes: bytes) -> None:
        with self._lock:
            self._latest_frame_jpeg = jpeg_bytes
            self._latest_frame_at = datetime.now(timezone.utc)

    def get_frame(self) -> bytes | None:
        with self._lock:
            return self._latest_frame_jpeg

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return self._build_status_locked()

    def _build_status_locked(self) -> dict[str, Any]:
        spots_list = [
            {
                "spot_id": s.spot_id,
                "state": s.state,
                "confidence": s.confidence,
                "video_time_sec": s.video_time_sec,
                "observed_at": s.observed_at,
            }
            for s in sorted(self._spots.values(), key=lambda item: item.spot_id)
        ]
        occupied = sum(1 for s in spots_list if s["state"] == "occupied")
        vacant = sum(1 for s in spots_list if s["state"] == "vacant")
        unknown = sum(1 for s in spots_list if s["state"] == "unknown")
        total = len(spots_list)

        # Never count unknown as vacant; rate is unavailable if any spot is unknown (R9)
        rate_available = total > 0 and unknown == 0
        occupancy_pct = round(100.0 * occupied / total, 1) if rate_available else None

        return {
            "total_spots": total,
            "occupied": occupied,
            "vacant": vacant,
            "unknown": unknown,
            "rate_available": rate_available,
            "occupancy_pct": occupancy_pct,
            "spots": spots_list,
            "alerts": list(self._alerts),
        }

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
        with self._lock:
            self._subscribers.add((loop, queue))
        return queue

    def unsubscribe(self, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers.discard((loop, queue))

    def _broadcast(self, event: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers)
        for loop, queue in subs:
            if not loop.is_closed():
                loop.call_soon_threadsafe(self._safe_put, queue, event)

    @staticmethod
    def _safe_put(queue: asyncio.Queue[dict[str, Any]], event: dict[str, Any]) -> None:
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        queue.put_nowait(event)


live_store = LiveStateStore()
