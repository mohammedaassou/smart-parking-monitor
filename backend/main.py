from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.auth import router as auth_router, seed_default_admin
from backend.db import Base, SessionLocal, engine, get_db
from backend.live_state import live_store
from backend.mqtt_worker import MQTTConsumerWorker
from backend.repository import ParkingRepository
from backend.routes_config import router as config_router
from backend.routes_live import router as live_router

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        repo = ParkingRepository(db)
        repo.ensure_defaults()
        seed_default_admin(db)
        live_store.set_configured_spots([s.spot_id for s in repo.list_active_spots()])
    finally:
        db.close()

    mqtt_worker = MQTTConsumerWorker(live_store)
    mqtt_worker.start()
    try:
        yield
    finally:
        mqtt_worker.stop()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Smart Parking Occupancy Detection & Alert System",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(auth_router)
    app.include_router(config_router)
    app.include_router(live_router)

    if FRONTEND_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        index_file = FRONTEND_DIR / "index.html"
        if index_file.is_file():
            return FileResponse(index_file)
        return {"message": "Smart Parking API running"}

    @app.get("/health", tags=["system"])
    def health(db: Session = Depends(get_db)) -> dict[str, str]:
        db.execute(text("SELECT 1"))
        return {"status": "ok"}

    return app


app = create_app()
