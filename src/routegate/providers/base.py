"""Base provider interface and shared OpenAI-compatible HTTP/SSE adapter."""

import json
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx

from routegate.schemas import ChatCompletionRequest, Tier


@dataclass(slots=True)
class ProviderResult:
    """Normalized result from a non-streaming upstream completion call."""

    status_code: int
    payload: dict[str, Any]
    model: str
    ttft_ms: float
    total_latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass(slots=True)
class StreamMetrics:
    """Mutable metrics populated as an upstream SSE stream progresses."""

    model: str
    status_code: int = 200
    ttft_ms: float | None = None
    total_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass(slots=True)
class StreamOpenResult:
    """Result of initiating an upstream streaming request."""

    status_code: int
    metrics: StreamMetrics
    stream: AsyncIterator[str] | None = None
    error_payload: dict[str, Any] | None = None


class BaseProvider(ABC):
    """Abstract interface implemented by all RouteGate provider adapters."""

    tier: Tier

    @abstractmethod
    async def chat_completion(
        self,
        request: ChatCompletionRequest,
        *,
        api_key_override: str | None = None,
    ) -> ProviderResult:
        """Execute a non-streaming chat completion request."""

    @abstractmethod
    async def stream_chat_completion(
        self,
        request: ChatCompletionRequest,
        *,
        api_key_override: str | None = None,
    ) -> StreamOpenResult:
        """Open a streaming SSE chat completion request."""

    @abstractmethod
    async def aclose(self) -> None:
        """Close underlying network resources."""


class OpenAICompatibleProvider(BaseProvider):
    """Shared adapter for any OpenAI-compatible /chat/completions endpoint."""

    def __init__(
        self,
        *,
        tier: Tier,
        base_url: str,
        default_model: str,
        api_key: str = "",
        timeout_seconds: float = 60.0,
        include_stream_usage: bool = False,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.tier = tier
        self._base_url = base_url.rstrip("/")
        self._default_model = default_model
        self._api_key = api_key
        self._include_stream_usage = include_stream_usage
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds)
        )

    @property
    def endpoint_url(self) -> str:
        """Full chat completions URL."""
        return f"{self._base_url}/chat/completions"

    def _build_headers(
        self, api_key_override: str | None = None
    ) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        effective_key = api_key_override if api_key_override else self._api_key
        if effective_key:
            headers["Authorization"] = f"Bearer {effective_key}"
        return headers

    def _build_payload(
        self, request: ChatCompletionRequest, *, stream: bool
    ) -> tuple[str, dict[str, Any]]:
        model = request.model or self._default_model
        payload = request.model_dump(exclude_none=True)
        payload["model"] = model
        payload["stream"] = stream
        if (
            stream
            and self._include_stream_usage
            and "stream_options" not in payload
        ):
            payload["stream_options"] = {"include_usage": True}
        return model, payload

    @staticmethod
    def _safe_parse_json(response: httpx.Response) -> dict[str, Any]:
        try:
            data = response.json()
            if isinstance(data, dict):
                return data
            return {"data": data}
        except ValueError:
            return {
                "error": {
                    "message": response.text or "Upstream returned non-JSON body",
                    "type": "upstream_error",
                }
            }

    async def chat_completion(
        self,
        request: ChatCompletionRequest,
        *,
        api_key_override: str | None = None,
    ) -> ProviderResult:
        model, payload = self._build_payload(request, stream=False)
        start = time.perf_counter()
        try:
            response = await self._client.post(
                self.endpoint_url,
                headers=self._build_headers(api_key_override),
                json=payload,
            )
        except httpx.TimeoutException as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return ProviderResult(
                status_code=504,
                payload={
                    "error": {
                        "message": f"Upstream timeout: {exc}",
                        "type": "timeout_error",
                    }
                },
                model=model,
                ttft_ms=elapsed_ms,
                total_latency_ms=elapsed_ms,
            )
        except httpx.HTTPError as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return ProviderResult(
                status_code=502,
                payload={
                    "error": {
                        "message": f"Upstream connection error: {exc}",
                        "type": "bad_gateway",
                    }
                },
                model=model,
                ttft_ms=elapsed_ms,
                total_latency_ms=elapsed_ms,
            )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        data = self._safe_parse_json(response)

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        resolved_model = str(data.get("model") or model)

        return ProviderResult(
            status_code=response.status_code,
            payload=data,
            model=resolved_model,
            ttft_ms=elapsed_ms,
            total_latency_ms=elapsed_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    async def stream_chat_completion(
        self,
        request: ChatCompletionRequest,
        *,
        api_key_override: str | None = None,
    ) -> StreamOpenResult:
        model, payload = self._build_payload(request, stream=True)
        metrics = StreamMetrics(model=model)
        start = time.perf_counter()

        try:
            http_request = self._client.build_request(
                "POST",
                self.endpoint_url,
                headers=self._build_headers(api_key_override),
                json=payload,
            )
            response = await self._client.send(http_request, stream=True)
        except httpx.TimeoutException as exc:
            metrics.status_code = 504
            metrics.total_latency_ms = (time.perf_counter() - start) * 1000.0
            return StreamOpenResult(
                status_code=504,
                metrics=metrics,
                error_payload={
                    "error": {
                        "message": f"Upstream timeout: {exc}",
                        "type": "timeout_error",
                    }
                },
            )
        except httpx.HTTPError as exc:
            metrics.status_code = 502
            metrics.total_latency_ms = (time.perf_counter() - start) * 1000.0
            return StreamOpenResult(
                status_code=502,
                metrics=metrics,
                error_payload={
                    "error": {
                        "message": f"Upstream connection error: {exc}",
                        "type": "bad_gateway",
                    }
                },
            )

        metrics.status_code = response.status_code
        if response.status_code >= 400:
            await response.aread()
            error_payload = self._safe_parse_json(response)
            await response.aclose()
            metrics.total_latency_ms = (time.perf_counter() - start) * 1000.0
            return StreamOpenResult(
                status_code=response.status_code,
                metrics=metrics,
                error_payload=error_payload,
            )

        async def _iter_sse() -> AsyncIterator[str]:
            try:
                async for raw_line in response.aiter_lines():
                    if not raw_line:
                        continue

                    if raw_line.startswith("data:"):
                        data_str = raw_line[len("data:") :].strip()
                        if data_str and data_str != "[DONE]":
                            if metrics.ttft_ms is None:
                                metrics.ttft_ms = (
                                    time.perf_counter() - start
                                ) * 1000.0
                            try:
                                chunk = json.loads(data_str)
                                if isinstance(chunk, dict):
                                    if chunk.get("model"):
                                        metrics.model = str(chunk["model"])
                                    usage = chunk.get("usage")
                                    if isinstance(usage, dict):
                                        metrics.prompt_tokens = int(
                                            usage.get("prompt_tokens") or 0
                                        )
                                        metrics.completion_tokens = int(
                                            usage.get("completion_tokens") or 0
                                        )
                            except json.JSONDecodeError:
                                pass

                    yield f"{raw_line}\n\n"
            finally:
                metrics.total_latency_ms = (
                    time.perf_counter() - start
                ) * 1000.0
                if metrics.ttft_ms is None:
                    metrics.ttft_ms = metrics.total_latency_ms
                await response.aclose()

        return StreamOpenResult(
            status_code=response.status_code,
            metrics=metrics,
            stream=_iter_sse(),
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
