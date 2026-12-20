"""Read and update the admin alert rule through the backend settings API."""
from contextlib import nullcontext
from dataclasses import asdict, dataclass

import httpx


class SettingsError(Exception):
    """An alert settings operation could not be completed."""


@dataclass(frozen=True, slots=True)
class AlertSettings:
    recipient_email: str
    threshold_pct: int
    hold_seconds: int
    reactivation_pct: int


class SettingsClient:
    def __init__(self, backend_url: str, http_client: httpx.Client | None = None) -> None:
        self._url = f"{backend_url.rstrip('/')}/api/settings"
        self._http_client = http_client

    def load(self, token: str) -> AlertSettings:
        with self._client() as client:
            return self._alert_fields(self._request(client, "GET", token))

    def save(self, token: str, alerts: AlertSettings) -> AlertSettings:
        with self._client() as client:
            current = self._request(client, "GET", token)
            # PUT replaces the full settings object. Keep the latest parking and source values.
            updated = self._request(client, "PUT", token, {**current, **asdict(alerts)})
            return self._alert_fields(updated)

    def _client(self):
        if self._http_client is not None:
            return nullcontext(self._http_client)
        return httpx.Client(timeout=5.0)

    def _request(
        self,
        client: httpx.Client,
        method: str,
        token: str,
        payload: dict | None = None,
    ) -> dict:
        try:
            response = client.request(
                method, self._url, headers={"Authorization": f"Bearer {token}"}, json=payload,
            )
        except httpx.RequestError as exc:
            raise SettingsError("Could not reach the backend. Try again.") from exc

        if response.status_code in (401, 403):
            raise SettingsError("Sign in again as an administrator to manage alert settings.")
        if not response.is_success:
            if response.status_code == 422:
                raise SettingsError(_validation_message(response))
            raise SettingsError(f"The backend could not complete the request ({response.status_code}).")

        try:
            data = response.json()
        except ValueError as exc:
            raise SettingsError("The backend returned unreadable settings.") from exc
        if not isinstance(data, dict):
            raise SettingsError("The backend returned unreadable settings.")
        return data

    @staticmethod
    def _alert_fields(data: dict) -> AlertSettings:
        try:
            return AlertSettings(
                recipient_email=data["recipient_email"],
                threshold_pct=data["threshold_pct"],
                hold_seconds=data["hold_seconds"],
                reactivation_pct=data["reactivation_pct"],
            )
        except KeyError as exc:
            raise SettingsError("The backend did not return all four alert settings.") from exc


def _validation_message(response: httpx.Response) -> str:
    try:
        detail = response.json()["detail"]
        if isinstance(detail, list) and detail:
            return detail[0]["msg"].removeprefix("Value error, ")
    except (ValueError, KeyError, TypeError, AttributeError):
        pass
    return "The backend did not accept these alert settings. Check the values and try again."
