from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.schemas import LoginRequest, TokenResponse, UserInfo
from backend.config import get_settings
from backend.db.models import AdminUser
from backend.db.session import get_db
from backend.services.security import (
    COOKIE_NAME,
    create_access_token,
    require_admin,
    verify_password,
)

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login", response_model=TokenResponse)
def login(
    body: LoginRequest,
    response: Response,
    db: Annotated[Session, Depends(get_db)],
) -> TokenResponse:
    """Authenticate an admin user with username + password and set JWT cookie (R14)."""
    user = db.scalar(select(AdminUser).where(AdminUser.username == body.username.strip()))
    if user is None or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password")

    token = create_access_token(user.username, user.role)
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=get_settings().access_token_expire_minutes * 60,
    )
    return TokenResponse(access_token=token, username=user.username, role=user.role)


@router.post("/logout")
def logout(response: Response) -> dict[str, str]:
    response.delete_cookie(key=COOKIE_NAME)
    return {"status": "logged_out"}


@router.get("/me", response_model=UserInfo)
def me(admin: Annotated[AdminUser, Depends(require_admin)]) -> UserInfo:
    return UserInfo(username=admin.username, role=admin.role)
