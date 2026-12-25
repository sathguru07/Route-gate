"""Frontier API provider adapter (OpenAI or OpenAI-compatible cloud endpoint)."""

import httpx

from routegate.config import Settings
from routegate.providers.base import OpenAICompatibleProvider
from routegate.schemas import Tier


class FrontierProvider(OpenAICompatibleProvider):
    """Adapter for cloud frontier OpenAI-compatible endpoints."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            tier=Tier.FRONTIER,
            base_url=settings.frontier_base_url,
            default_model=settings.frontier_default_model,
            api_key=settings.frontier_api_key,
            timeout_seconds=settings.upstream_timeout_seconds,
            include_stream_usage=True,
            client=client,
        )
