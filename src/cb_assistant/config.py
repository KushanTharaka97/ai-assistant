"""Typed application settings loaded from environment variables via pydantic-settings.

Why: centralize all configuration (Gemini, Pinecone, LangSmith, rate limits, RLM bounds)
so no module reads `os.environ` directly and secrets stay wrapped in `SecretStr`.

Task: T01  (see docs/todo/T01-*.md)
"""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class RateLimitConfig(BaseModel):
    """Token-bucket rate limit parameters parsed from `capacity,refill_per_sec`."""

    capacity: int = Field(gt=0)
    refill_per_sec: float = Field(gt=0.0)


def parse_rate_limit(value: str | RateLimitConfig | dict[str, object]) -> RateLimitConfig:
    """Parse a `capacity,refill` string (or mapping/model) into `RateLimitConfig`."""
    if isinstance(value, RateLimitConfig):
        return value
    if isinstance(value, dict):
        return RateLimitConfig.model_validate(value)
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",")]
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(f"Rate limit must be 'capacity,refill_per_sec', got {value!r}")
        try:
            capacity = int(parts[0])
            refill = float(parts[1])
        except ValueError as exc:
            raise ValueError(
                f"Rate limit values must be numeric 'int,float', got {value!r}"
            ) from exc
        return RateLimitConfig(capacity=capacity, refill_per_sec=refill)
    raise ValueError(f"Unsupported rate limit value type: {type(value).__name__}")


class Settings(BaseSettings):
    """Application settings covering every variable defined in `.env.example`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Gemini ---
    google_api_key: SecretStr
    gemini_fast_model: str = "gemini-2.5-flash"
    gemini_pro_model: str = "gemini-2.5-pro"
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = Field(default=768, gt=0)

    # --- Pinecone ---
    pinecone_api_key: SecretStr
    pinecone_index: str = "cb-knowledge"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    hybrid_alpha: float = Field(default=0.6, ge=0.0, le=1.0)

    # --- LangSmith ---
    langsmith_tracing: bool = True
    langsmith_api_key: SecretStr = SecretStr("")
    langsmith_project: str = "cb-ai-assistant"
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    # --- App ---
    app_env: Literal["dev", "staging", "prod", "test"] = "dev"
    jwt_secret: SecretStr
    jwt_ttl_minutes: int = Field(default=60, gt=0)
    assumed_today: date = date(2026, 12, 12)
    api_base_url: str = "http://localhost:8000"
    mcp_server_url: str = "http://localhost:8001/mcp"
    checkpoint_db: Path = Path("./.data/checkpoints.sqlite")
    memory_db: Path = Path("./.data/memory.sqlite")

    # --- Rate limits (token bucket: capacity, refill tokens/sec) ---
    rate_limit_viewer: Annotated[RateLimitConfig, NoDecode] = Field(
        default_factory=lambda: RateLimitConfig(capacity=10, refill_per_sec=0.2)
    )
    rate_limit_analyst: Annotated[RateLimitConfig, NoDecode] = Field(
        default_factory=lambda: RateLimitConfig(capacity=20, refill_per_sec=0.5)
    )
    rate_limit_admin: Annotated[RateLimitConfig, NoDecode] = Field(
        default_factory=lambda: RateLimitConfig(capacity=40, refill_per_sec=1.0)
    )

    # --- RLM & tool guard rails ---
    rlm_max_depth: int = Field(default=2, ge=1)
    rlm_max_subagent_calls: int = Field(default=12, ge=1)
    rlm_batch_size: int = Field(default=4, ge=1)
    rlm_timeout_seconds: float = Field(default=90.0, gt=0.0)
    tool_timeout_seconds: float = Field(default=15.0, gt=0.0)

    # --- Demo fault-injection switches (ignored when app_env == "prod") ---
    fail_llm: bool = False
    fail_pinecone: bool = False
    fail_mcp: bool = False

    @field_validator("rate_limit_viewer", "rate_limit_analyst", "rate_limit_admin", mode="before")
    @classmethod
    def _validate_rate_limit(
        cls,
        value: str | RateLimitConfig | dict[str, object],
    ) -> RateLimitConfig:
        return parse_rate_limit(value)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached singleton `Settings` instance.

    Call `get_settings.cache_clear()` in tests when overriding environment variables.
    """
    return Settings()  # type: ignore[call-arg]
