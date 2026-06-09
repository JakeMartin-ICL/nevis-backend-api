from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/nevis"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


# Settings are process-wide in normal use, so avoid reparsing .env per dependency call.
@lru_cache
def get_settings() -> Settings:
    return Settings()
