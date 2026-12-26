"""FastAPI application exposing OpenAI-compatible proxy, stats, cache & fallback."""

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Query, Response
from fastapi.responses import JSONResponse, StreamingResponse

from routegate import __version__
from routegate.cache import ResponseCache, build_cache_key
from routegate.config import Settings, get_settings
from routegate.providers import BaseProvider, FrontierProvider, LocalProvider
from routegate.schemas import ChatCompletionRequest, Tier
from routegate.telemetry import (
    TelemetryLogger,
    TelemetryRecord,
    TelemetryStats,
    estimate_cost_usd,
)

FALLBACK_STATUS_CODES: frozenset[int] = frozenset({429, 502, 503, 504})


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


def parse_bool_header(
    raw: str | None,
    *,
    default: bool,
    header_name: str,
) -> bool:
    """Parse an optional boolean header (true/false/1/0/yes/no)."""
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise HTTPException(
        status_code=400,
        detail=f"Invalid {header_name} '{raw}'. Expected 'true' or 'false'.",
    )


def opposite_tier(tier: Tier) -> Tier:
    """Return the fallback tier opposite to the primary tier."""
    return Tier.FRONTIER if tier == Tier.LOCAL else Tier.LOCAL


def create_app(
    *,
    settings: Settings | None = None,
    local_provider: BaseProvider | None = None,
    frontier_provider: BaseProvider | None = None,
    telemetry_logger: TelemetryLogger | None = None,
    response_cache: ResponseCache | None = None,
) -> FastAPI:
    """Build and configure the RouteGate FastAPI application."""
    cfg = settings or get_settings()
    providers: dict[Tier, BaseProvider] = {
        Tier.LOCAL: local_provider or LocalProvider(cfg),
        Tier.FRONTIER: frontier_provider or FrontierProvider(cfg),
    }
    telemetry = telemetry_logger or TelemetryLogger(cfg.routegate_db_path)
    cache = response_cache or ResponseCache(
        cfg.routegate_db_path,
        ttl_seconds=cfg.cache_ttl_seconds,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await telemetry.initialize()
        await cache.initialize()
        try:
            yield
        finally:
            for provider in providers.values():
                await provider.aclose()
            await cache.close()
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
    app.state.cache = cache

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/v1/stats", response_model=TelemetryStats)
    async def stats() -> TelemetryStats:
        return await telemetry.get_stats()

    @app.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatCompletionRequest,
        header_tier: str | None = Header(default=None, alias="x-routegate-tier"),
        query_tier: str | None = Query(default=None, alias="x-routegate-tier"),
        header_fallback: str | None = Header(
            default=None, alias="x-routegate-fallback"
        ),
        header_cache: str | None = Header(
            default=None, alias="x-routegate-cache"
        ),
    ) -> Response:
        primary_tier = resolve_tier(header_tier=header_tier, query_tier=query_tier)
        fallback_enabled = parse_bool_header(
            header_fallback,
            default=cfg.enable_fallback,
            header_name="x-routegate-fallback",
        )
        cache_enabled = parse_bool_header(
            header_cache,
            default=cfg.enable_cache,
            header_name="x-routegate-cache",
        )

        if not body.stream:
            cache_eligible = cache_enabled and body.temperature == 0.0
            resolved_model = body.model or (
                cfg.local_default_model
                if primary_tier == Tier.LOCAL
                else cfg.frontier_default_model
            )
            cache_key = (
                build_cache_key(
                    tier=primary_tier,
                    resolved_model=resolved_model,
                    request=body,
                )
                if cache_eligible
                else None
            )

            if cache_key is not None:
                cache_start = time.perf_counter()
                cached = await cache.get(cache_key)
                if cached is not None:
                    lookup_ms = round(
                        (time.perf_counter() - cache_start) * 1000.0, 3
                    )
                    await telemetry.log(
                        TelemetryRecord(
                            model=cached.model,
                            tier=cached.tier,
                            ttft_ms=lookup_ms,
                            total_latency_ms=lookup_ms,
                            prompt_tokens=cached.prompt_tokens,
                            completion_tokens=cached.completion_tokens,
                            estimated_cost_usd=0.0,
                            status_code=200,
                            cache_hit=True,
                            fallback_used=False,
                        )
                    )
                    return JSONResponse(
                        content=cached.payload,
                        status_code=200,
                        headers={"x-routegate-cache": "HIT"},
                    )

            active_tier = primary_tier
            fallback_used = False
            result = await providers[active_tier].chat_completion(body)

            if fallback_enabled and result.status_code in FALLBACK_STATUS_CODES:
                active_tier = opposite_tier(primary_tier)
                fallback_used = True
                fallback_body = body.model_copy(update={"model": None})
                result = await providers[active_tier].chat_completion(
                    fallback_body
                )

            cost_usd = estimate_cost_usd(
                model=result.model,
                tier=active_tier,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                default_input_per_1m=cfg.frontier_default_input_cost_per_1m,
                default_output_per_1m=cfg.frontier_default_output_cost_per_1m,
            )
            await telemetry.log(
                TelemetryRecord(
                    model=result.model,
                    tier=active_tier,
                    ttft_ms=round(result.ttft_ms, 3),
                    total_latency_ms=round(result.total_latency_ms, 3),
                    prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens,
                    estimated_cost_usd=cost_usd,
                    status_code=result.status_code,
                    cache_hit=False,
                    fallback_used=fallback_used,
                )
            )

            response_headers: dict[str, str] = {}
            if cache_key is not None and result.status_code == 200:
                await cache.set(
                    cache_key=cache_key,
                    payload=result.payload,
                    model=result.model,
                    tier=active_tier,
                    prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens,
                )
                response_headers["x-routegate-cache"] = "MISS"
            if fallback_used:
                response_headers["x-routegate-fallback"] = "true"

            return JSONResponse(
                content=result.payload,
                status_code=result.status_code,
                headers=response_headers,
            )

        # Streaming path
        active_tier = primary_tier
        fallback_used = False
        opened = await providers[active_tier].stream_chat_completion(body)

        if (
            opened.stream is None
            and fallback_enabled
            and opened.status_code in FALLBACK_STATUS_CODES
        ):
            active_tier = opposite_tier(primary_tier)
            fallback_used = True
            fallback_body = body.model_copy(update={"model": None})
            opened = await providers[active_tier].stream_chat_completion(
                fallback_body
            )

        if opened.stream is None:
            await telemetry.log(
                TelemetryRecord(
                    model=opened.metrics.model,
                    tier=active_tier,
                    ttft_ms=round(opened.metrics.total_latency_ms, 3),
                    total_latency_ms=round(opened.metrics.total_latency_ms, 3),
                    prompt_tokens=0,
                    completion_tokens=0,
                    estimated_cost_usd=0.0,
                    status_code=opened.status_code,
                    cache_hit=False,
                    fallback_used=fallback_used,
                )
            )
            error_headers = {"x-routegate-fallback": "true"} if fallback_used else {}
            return JSONResponse(
                content=opened.error_payload or {},
                status_code=opened.status_code,
                headers=error_headers,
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
                    tier=active_tier,
                    prompt_tokens=metrics.prompt_tokens,
                    completion_tokens=metrics.completion_tokens,
                    default_input_per_1m=cfg.frontier_default_input_cost_per_1m,
                    default_output_per_1m=cfg.frontier_default_output_cost_per_1m,
                )
                await telemetry.log(
                    TelemetryRecord(
                        model=metrics.model,
                        tier=active_tier,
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
                        cache_hit=False,
                        fallback_used=fallback_used,
                    )
                )

        stream_headers = {
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
        if fallback_used:
            stream_headers["x-routegate-fallback"] = "true"

        return StreamingResponse(
            sse_generator(),
            status_code=opened.status_code,
            media_type="text/event-stream",
            headers=stream_headers,
        )

    return app


app = create_app()
