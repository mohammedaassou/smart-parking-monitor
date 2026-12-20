from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI
from fastapi.responses import RedirectResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.api.auth import router as auth_router
from backend.api.config import router as config_router
from backend.api.live import router as live_router
from backend.db.repository import ParkingRepository
from backend.db.session import Base, SessionLocal, engine, get_db
from backend.services.mqtt_worker import MQTTConsumerWorker
from backend.services.security import seed_default_admin


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        ParkingRepository(db).ensure_defaults()
        seed_default_admin(db)
    finally:
        db.close()

    mqtt_worker = MQTTConsumerWorker()
    mqtt_worker.start()
    try:
        yield
    finally:
        mqtt_worker.stop()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Smart Parking Occupancy Detection & Alert System",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.include_router(auth_router)
    app.include_router(config_router)
    app.include_router(live_router)

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    @app.get("/health", tags=["system"])
    def health(db: Annotated[Session, Depends(get_db)]) -> dict[str, str]:
        db.execute(text("SELECT 1"))
        return {"status": "ok"}

    return app


app = create_app()
