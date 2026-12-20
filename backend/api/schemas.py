from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str
    role: str


class UserInfo(BaseModel):
    username: str
    role: str


class SpotIn(BaseModel):
    spot_id: str = Field(..., min_length=1, max_length=32)
    polygon: list[list[float]] = Field(..., min_length=3)

    @field_validator("spot_id")
    @classmethod
    def clean_spot_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("spot_id cannot be blank")
        return cleaned

    @field_validator("polygon")
    @classmethod
    def validate_polygon(cls, points: list[list[float]]) -> list[list[float]]:
        for pt in points:
            if len(pt) != 2:
                raise ValueError("Each polygon vertex must be [x, y]")
        return points


class SpotOut(BaseModel):
    id: int
    spot_id: str
    polygon: list[list[float]]
    is_active: bool


class SpotsUpdateRequest(BaseModel):
    spots: list[SpotIn]

    @model_validator(mode="after")
    def reject_duplicate_ids(self) -> "SpotsUpdateRequest":
        seen: set[str] = set()
        for item in self.spots:
            key = item.spot_id.lower()
            if key in seen:
                raise ValueError(f"Duplicate spot_id: '{item.spot_id}'")
            seen.add(key)
        return self


class SettingsOut(BaseModel):
    parking_name: str
    source_type: Literal["mp4", "rtsp", "http"]
    source_uri: str
    threshold_pct: int
    hold_seconds: int
    reactivation_pct: int
    recipient_email: str


class SettingsUpdateRequest(BaseModel):
    parking_name: str = Field(..., min_length=1, max_length=100)
    source_type: Literal["mp4", "rtsp", "http"]
    source_uri: str = Field(..., min_length=1)
    threshold_pct: int = Field(..., ge=1, le=100)
    hold_seconds: int = Field(..., ge=0, le=3600)
    reactivation_pct: int = Field(..., ge=0, le=99)
    recipient_email: str = Field(..., min_length=3, max_length=255)

    @model_validator(mode="after")
    def check_hysteresis(self) -> "SettingsUpdateRequest":
        if self.reactivation_pct >= self.threshold_pct:
            raise ValueError("reactivation_pct must be strictly lower than threshold_pct")
        return self
