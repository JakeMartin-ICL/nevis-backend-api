from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/nevis"
    api_key: SecretStr = Field(min_length=32)
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    enable_test_deletion: bool = False

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


# Settings are process-wide in normal use, so avoid reparsing .env per dependency call.
@lru_cache
def get_settings() -> Settings:
    return Settings()
