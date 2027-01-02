"""Application settings loaded from environment variables / .env."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for RouteGate."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Local provider (Ollama or any OpenAI-compatible local endpoint)
    local_base_url: str = "http://localhost:11434/v1"
    local_default_model: str = "llama3.2"
    local_api_key: str = ""

    # Frontier provider (OpenAI or any OpenAI-compatible cloud endpoint)
    frontier_base_url: str = "https://api.openai.com/v1"
    frontier_api_key: str = ""
    frontier_default_model: str = "gpt-4o-mini"

    # Upstream HTTP client settings
    upstream_timeout_seconds: float = Field(default=60.0, gt=0.0)

    # SQLite telemetry database path
    routegate_db_path: str = "routegate.db"

    # Fallback frontier pricing (USD per 1M tokens) when a model is not in the table
    frontier_default_input_cost_per_1m: float = Field(default=0.15, ge=0.0)
    frontier_default_output_cost_per_1m: float = Field(default=0.60, ge=0.0)

    # v0.2 resilience & caching defaults
    enable_fallback: bool = False
    enable_cache: bool = True
    cache_ttl_seconds: int = Field(default=300, ge=0)

    # v0.3 automatic smart routing defaults
    default_routing_mode: Literal["auto", "bandit", "local", "frontier"] = "auto"
    router_frontier_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    # v0.4 contextual bandit defaults
    bandit_exploration_c: float = Field(default=1.0, ge=0.0)
    bandit_cost_penalty: float = Field(default=0.15, ge=0.0, le=1.0)

    # v0.6 single-key & pass-through auth defaults
    allow_passthrough_auth: bool = True

    def is_local_tier_self_hosted(self) -> bool:
        """Return True if Tier 1 (local_base_url) points to a free local/self-hosted server."""
        from routegate.telemetry.pricing import is_local_url

        return is_local_url(self.local_base_url)

    def effective_local_api_key(self) -> str:
        """Return Tier 1 API key, automatically reusing FRONTIER_API_KEY for cloud Tier 1."""
        if self.local_api_key:
            return self.local_api_key
        if not self.is_local_tier_self_hosted() and self.frontier_api_key:
            return self.frontier_api_key
        return ""


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
