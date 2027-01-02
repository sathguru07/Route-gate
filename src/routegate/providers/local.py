"""Local model provider adapter (Ollama or OpenAI-compatible local server)."""

import httpx

from routegate.config import Settings
from routegate.providers.base import OpenAICompatibleProvider
from routegate.schemas import Tier


class LocalProvider(OpenAICompatibleProvider):
    """Adapter for local OpenAI-compatible endpoints (e.g. Ollama)."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            tier=Tier.LOCAL,
            base_url=settings.local_base_url,
            default_model=settings.local_default_model,
            api_key=settings.effective_local_api_key(),
            timeout_seconds=settings.upstream_timeout_seconds,
            include_stream_usage=not settings.is_local_tier_self_hosted(),
            client=client,
        )
