from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.auth import router as auth_router, seed_default_admin
from backend.db import Base, SessionLocal, engine, get_db
from backend.repository import ParkingRepository
from backend.routes_config import router as config_router


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        ParkingRepository(db).ensure_defaults()
        seed_default_admin(db)
    finally:
        db.close()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Smart Parking Occupancy Detection & Alert System",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(auth_router)
    app.include_router(config_router)

    @app.get("/health", tags=["system"])
    def health(db: Session = Depends(get_db)) -> dict[str, str]:
        db.execute(text("SELECT 1"))
        return {"status": "ok"}

    return app


app = create_app()
