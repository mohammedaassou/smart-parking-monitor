from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql+psycopg://parking_user:parking_pass_change_me@localhost:5432/smart_parking"
    app_secret_key: str = "dev-secret-change-in-production"
    access_token_expire_minutes: int = 480

    admin_username: str = "admin"
    admin_password: str = "change_me_admin_pass"

    mqtt_host: str = "localhost"
    mqtt_port: int = 1883
    mqtt_topic_prefix: str = "parking"

    resend_api_key: str = ""
    alert_from_email: str = "alerts@example.com"
    grafana_url: str = "http://localhost:3000"


@lru_cache
def get_settings() -> Settings:
    return Settings()
