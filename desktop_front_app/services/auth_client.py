"""FastAPI `/auth/login` client for desktop_front_app admin authentication."""
from __future__ import annotations

from dataclasses import dataclass

import httpx


class AuthError(Exception):
    """Raised when admin authentication fails or the backend is unreachable."""


@dataclass(frozen=True, slots=True)
class AuthSession:
    """Authenticated admin session returned by FastAPI `/auth/login` (R14)."""

    access_token: str
    username: str
    role: str


def login_admin(
    backend_url: str,
    username: str,
    password: str,
    http_client: httpx.Client | None = None,
) -> AuthSession:
    """Verify username and password against `/auth/login` so unauthorized users cannot enter."""
    clean_user = username.strip()
    if not clean_user or not password:
        raise AuthError("Enter both username and password.")

    base = backend_url.rstrip("/")
    own_client = http_client is None
    client = http_client or httpx.Client(timeout=5.0)
    try:
        resp = client.post(
            f"{base}/auth/login",
            json={"username": clean_user, "password": password},
        )
        if resp.status_code == 200:
            data = resp.json()
            return AuthSession(
                access_token=str(data["access_token"]),
                username=str(data["username"]),
                role=str(data["role"]),
            )
        detail = ""
        try:
            detail = str(resp.json().get("detail", ""))
        except (ValueError, KeyError, AttributeError):
            detail = resp.text
        raise AuthError(detail or f"Login failed ({resp.status_code})")
    except AuthError:
        raise
    except (httpx.HTTPError, ValueError) as exc:
        raise AuthError(f"Backend unreachable at {base}: {exc}") from exc
    finally:
        if own_client:
            client.close()
