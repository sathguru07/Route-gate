"""FastAPI application exposing OpenAI-compatible POST /v1/chat/completions."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Query, Response
from fastapi.responses import JSONResponse, StreamingResponse

from routegate import __version__
from routegate.config import Settings, get_settings
from routegate.providers import BaseProvider, FrontierProvider, LocalProvider
from routegate.schemas import ChatCompletionRequest, Tier
from routegate.telemetry import (
    TelemetryLogger,
    TelemetryRecord,
    estimate_cost_usd,
)


def resolve_tier(
    header_tier: str | None,
    query_tier: str | None,
) -> Tier:
    """Resolve routing tier from header or query param, defaulting to local."""
    raw = header_tier if header_tier is not None else query_tier
    if raw is None or not raw.strip():
        return Tier.LOCAL

    normalized = raw.strip().lower()
    try:
        return Tier(normalized)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Invalid x-routegate-tier '{raw}'. "
                "Expected 'local' or 'frontier'."
            ),
        ) from exc


def create_app(
    *,
    settings: Settings | None = None,
    local_provider: BaseProvider | None = None,
    frontier_provider: BaseProvider | None = None,
    telemetry_logger: TelemetryLogger | None = None,
) -> FastAPI:
    """Build and configure the RouteGate FastAPI application."""
    cfg = settings or get_settings()
    providers: dict[Tier, BaseProvider] = {
        Tier.LOCAL: local_provider or LocalProvider(cfg),
        Tier.FRONTIER: frontier_provider or FrontierProvider(cfg),
    }
    telemetry = telemetry_logger or TelemetryLogger(cfg.routegate_db_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await telemetry.initialize()
        try:
            yield
        finally:
            for provider in providers.values():
                await provider.aclose()
            await telemetry.close()

    app = FastAPI(
        title="RouteGate",
        version=__version__,
        description="OpenAI-compatible LLM proxy and telemetry logger.",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.providers = providers
    app.state.telemetry = telemetry

    @app.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatCompletionRequest,
        header_tier: str | None = Header(default=None, alias="x-routegate-tier"),
        query_tier: str | None = Query(default=None, alias="x-routegate-tier"),
    ) -> Response:
        tier = resolve_tier(header_tier=header_tier, query_tier=query_tier)
        provider = providers[tier]

        if not body.stream:
            result = await provider.chat_completion(body)
            cost_usd = estimate_cost_usd(
                model=result.model,
                tier=tier,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                default_input_per_1m=cfg.frontier_default_input_cost_per_1m,
                default_output_per_1m=cfg.frontier_default_output_cost_per_1m,
            )
            await telemetry.log(
                TelemetryRecord(
                    model=result.model,
                    tier=tier,
                    ttft_ms=round(result.ttft_ms, 3),
                    total_latency_ms=round(result.total_latency_ms, 3),
                    prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens,
                    estimated_cost_usd=cost_usd,
                    status_code=result.status_code,
                )
            )
            return JSONResponse(
                content=result.payload,
                status_code=result.status_code,
            )

        opened = await provider.stream_chat_completion(body)
        if opened.stream is None:
            await telemetry.log(
                TelemetryRecord(
                    model=opened.metrics.model,
                    tier=tier,
                    ttft_ms=round(opened.metrics.total_latency_ms, 3),
                    total_latency_ms=round(opened.metrics.total_latency_ms, 3),
                    prompt_tokens=0,
                    completion_tokens=0,
                    estimated_cost_usd=0.0,
                    status_code=opened.status_code,
                )
            )
            return JSONResponse(
                content=opened.error_payload or {},
                status_code=opened.status_code,
            )

        upstream_stream = opened.stream
        metrics = opened.metrics

        async def sse_generator() -> AsyncIterator[str]:
            try:
                async for chunk in upstream_stream:
                    yield chunk
            finally:
                cost_usd = estimate_cost_usd(
                    model=metrics.model,
                    tier=tier,
                    prompt_tokens=metrics.prompt_tokens,
                    completion_tokens=metrics.completion_tokens,
                    default_input_per_1m=cfg.frontier_default_input_cost_per_1m,
                    default_output_per_1m=cfg.frontier_default_output_cost_per_1m,
                )
                await telemetry.log(
                    TelemetryRecord(
                        model=metrics.model,
                        tier=tier,
                        ttft_ms=(
                            round(metrics.ttft_ms, 3)
                            if metrics.ttft_ms is not None
                            else None
                        ),
                        total_latency_ms=round(metrics.total_latency_ms, 3),
                        prompt_tokens=metrics.prompt_tokens,
                        completion_tokens=metrics.completion_tokens,
                        estimated_cost_usd=cost_usd,
                        status_code=metrics.status_code,
                    )
                )

        return StreamingResponse(
            sse_generator(),
            status_code=opened.status_code,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()
