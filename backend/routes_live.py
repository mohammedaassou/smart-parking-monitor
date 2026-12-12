import asyncio
from datetime import datetime
import json

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.db import get_db
from backend.live_state import live_store
from backend.models import Observation, Spot

router = APIRouter(tags=["live"])


@router.get("/api/status")
def get_live_status() -> dict:
    """Return current occupancy counts, percentage, per-spot states, and alerts (R3, R9)."""
    data = live_store.get_status()
    data["grafana_url"] = get_settings().grafana_url
    return data


@router.get("/api/events")
async def sse_events(request: Request) -> StreamingResponse:
    """Server-Sent Events stream pushing live occupancy updates & in-app alerts (R3, R16)."""
    loop = asyncio.get_running_loop()
    queue = live_store.subscribe(loop)

    async def event_generator():
        try:
            initial = {"type": "status", "data": live_store.get_status()}
            yield f"data: {json.dumps(initial)}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {json.dumps(event)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            live_store.unsubscribe(loop, queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/api/internal/frame", status_code=status.HTTP_204_NO_CONTENT)
async def ingest_annotated_frame(request: Request) -> None:
    """Internal endpoint for vision-service to push latest annotated JPEG frame."""
    body = await request.body()
    if body:
        live_store.update_frame(body)


@router.get("/video_feed")
async def video_feed(request: Request) -> StreamingResponse:
    """HTTP MJPEG stream displaying live annotated parking video (R3)."""

    async def frame_stream():
        while not await request.is_disconnected():
            frame = live_store.get_frame()
            if frame is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                )
            await asyncio.sleep(0.2)

    return StreamingResponse(
        frame_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.get("/api/history")
def get_history(
    start: str = Query(..., description="ISO-8601 start datetime"),
    end: str = Query(..., description="ISO-8601 end datetime"),
    db: Session = Depends(get_db),
) -> dict:
    """Query occupancy observations over a validated period (R7)."""
    try:
        start_dt = datetime.fromisoformat(start.replace("Z", "+00:00"))
        end_dt = datetime.fromisoformat(end.replace("Z", "+00:00"))
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid date format; expected ISO-8601",
        ) from exc

    if start_dt >= end_dt:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid period: 'start' must be strictly earlier than 'end'",
        )

    stmt = (
        select(Observation, Spot.spot_id)
        .join(Spot, Observation.spot_pk == Spot.id)
        .where(Observation.observed_at >= start_dt, Observation.observed_at <= end_dt)
        .order_by(Observation.observed_at.asc())
        .limit(2000)
    )
    rows = db.execute(stmt).all()
    items = [
        {
            "spot_id": spot_id,
            "state": obs.state,
            "confidence": obs.confidence,
            "video_time_sec": obs.video_time_sec,
            "observed_at": obs.observed_at.isoformat(),
            "processed_at": obs.processed_at.isoformat(),
        }
        for obs, spot_id in rows
    ]
    return {"start": start_dt.isoformat(), "end": end_dt.isoformat(), "count": len(items), "items": items}
