"""Application settings loaded from environment / .env."""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str = "sk-ant-replace-me"

    router_model: str = "claude-haiku-4-5"
    answer_model: str = "claude-sonnet-4-5"
    planner_model: str = "claude-sonnet-4-5"

    hitl_strict: bool = True
    confidence_threshold: float = 0.75
    max_tool_calls_per_turn: int = 6

    db_url: str = "sqlite:///./acme.db"
    chroma_dir: str = "./.chroma"

    fail_billing: bool = False
    fail_ticketing: bool = False
    fail_crm: bool = False


settings = Settings()
