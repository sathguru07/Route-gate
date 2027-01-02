"""FastAPI application exposing OpenAI-compatible proxy, smart/bandit routing, feedback & stats."""

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from routegate import __version__
from routegate.cache import ResponseCache, build_cache_key
from routegate.config import Settings, get_settings
from routegate.dashboard import load_dashboard_html
from routegate.providers import BaseProvider, FrontierProvider, LocalProvider
from routegate.routing import (
    BanditArmStats,
    ContextualBanditRouter,
    HeuristicRouter,
    PromptBucket,
    RoutingDecision,
    score_to_bucket,
)
from routegate.schemas import ChatCompletionRequest, FeedbackRequest, Tier
from routegate.telemetry import (
    TelemetryLogger,
    TelemetryRecord,
    TelemetryStats,
    estimate_cost_usd,
    estimate_savings_usd,
)

FALLBACK_STATUS_CODES: frozenset[int] = frozenset({429, 502, 503, 504})


class FeedbackResponse(BaseModel):
    """Response returned by POST /v1/feedback after updating bandit weights."""

    request_id: str
    tier: Tier
    bucket: PromptBucket
    score: float
    arm_stats: BanditArmStats


async def resolve_routing_decision(
    *,
    body: ChatCompletionRequest,
    header_tier: str | None,
    query_tier: str | None,
    default_mode: str,
    router: HeuristicRouter,
    bandit: ContextualBanditRouter,
) -> tuple[RoutingDecision, PromptBucket]:
    """Resolve tier from explicit header/query ('local'|'frontier'), 'auto', or 'bandit'."""
    raw = header_tier if header_tier is not None else query_tier
    mode = default_mode if (raw is None or not raw.strip()) else raw.strip().lower()

    if mode == "auto":
        decision = router.decide(body)
        return decision, score_to_bucket(decision.score)

    if mode == "bandit":
        decision = await bandit.decide(body)
        return decision, score_to_bucket(decision.score)

    try:
        explicit_tier = Tier(mode)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Invalid x-routegate-tier '{raw}'. "
                "Expected 'auto', 'bandit', 'local', or 'frontier'."
            ),
        ) from exc

    heuristic_score = router.decide(body).score
    return (
        RoutingDecision(
            tier=explicit_tier,
            score=heuristic_score,
            reason=f"explicit:{explicit_tier.value}",
            signals=["explicit_tier"],
        ),
        score_to_bucket(heuristic_score),
    )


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


def normalize_auto_model(body: ChatCompletionRequest) -> ChatCompletionRequest:
    """Treat model='auto' as omitted so the chosen tier uses its default model."""
    if body.model is not None and body.model.strip().lower() == "auto":
        return body.model_copy(update={"model": None})
    return body


def extract_bearer_token(authorization: str | None) -> str | None:
    """Extract a Bearer API key from an incoming Authorization header, if present."""
    if not authorization:
        return None
    parts = authorization.strip().split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
        return parts[1].strip()
    return None


def create_app(
    *,
    settings: Settings | None = None,
    local_provider: BaseProvider | None = None,
    frontier_provider: BaseProvider | None = None,
    telemetry_logger: TelemetryLogger | None = None,
    response_cache: ResponseCache | None = None,
    router: HeuristicRouter | None = None,
    bandit_router: ContextualBanditRouter | None = None,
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
    smart_router = router or HeuristicRouter(
        frontier_threshold=cfg.router_frontier_threshold
    )
    bandit = bandit_router or ContextualBanditRouter(
        cfg.routegate_db_path,
        heuristic_router=smart_router,
        exploration_c=cfg.bandit_exploration_c,
        cost_penalty=cfg.bandit_cost_penalty,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await telemetry.initialize()
        await cache.initialize()
        await bandit.initialize()
        try:
            yield
        finally:
            for provider in providers.values():
                await provider.aclose()
            await bandit.close()
            await cache.close()
            await telemetry.close()

    app = FastAPI(
        title="RouteGate",
        version=__version__,
        description=(
            "OpenAI-compatible LLM proxy with heuristic & bandit routing, "
            "feedback loop, caching, fallback & telemetry."
        ),
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.providers = providers
    app.state.telemetry = telemetry
    app.state.cache = cache
    app.state.router = smart_router
    app.state.bandit = bandit

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/dashboard", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        return HTMLResponse(content=load_dashboard_html())

    @app.get("/v1/stats", response_model=TelemetryStats)
    async def stats() -> TelemetryStats:
        return await telemetry.get_stats()

    @app.get("/v1/requests")
    async def recent_requests(
        limit: int = Query(default=25, ge=1, le=200),
    ) -> list[dict[str, Any]]:
        return await telemetry.fetch_recent(limit=limit)

    @app.get("/v1/bandit/stats", response_model=list[BanditArmStats])
    async def bandit_stats() -> list[BanditArmStats]:
        return await bandit.get_all_arms()

    @app.post("/v1/route/preview", response_model=RoutingDecision)
    async def preview_route(
        body: ChatCompletionRequest,
        header_tier: str | None = Header(default=None, alias="x-routegate-tier"),
        query_tier: str | None = Query(default=None, alias="x-routegate-tier"),
    ) -> RoutingDecision:
        """Dry-run the heuristic or bandit router without calling any upstream LLM."""
        decision, _bucket = await resolve_routing_decision(
            body=body,
            header_tier=header_tier,
            query_tier=query_tier,
            default_mode=cfg.default_routing_mode,
            router=smart_router,
            bandit=bandit,
        )
        return decision

    @app.post("/v1/feedback", response_model=FeedbackResponse)
    async def submit_feedback(payload: FeedbackRequest) -> FeedbackResponse:
        """Record quality feedback for a request_id and update the bandit arm."""
        row = await telemetry.record_feedback(
            request_id=payload.request_id,
            score=payload.score,
        )
        if row is None:
            raise HTTPException(
                status_code=404,
                detail=f"Request '{payload.request_id}' not found.",
            )

        tier = Tier(row["tier"])
        raw_bucket = str(row.get("prompt_bucket") or "low")
        bucket: PromptBucket = (
            raw_bucket if raw_bucket in ("low", "medium", "high") else "low"  # type: ignore[assignment]
        )
        arm_stats = await bandit.update(
            bucket=bucket,
            tier=tier,
            quality_score=payload.score,
        )
        return FeedbackResponse(
            request_id=payload.request_id,
            tier=tier,
            bucket=bucket,
            score=payload.score,
            arm_stats=arm_stats,
        )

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
        authorization: str | None = Header(default=None, alias="authorization"),
    ) -> Response:
        request_id = uuid.uuid4().hex
        passthrough_key = (
            extract_bearer_token(authorization)
            if cfg.allow_passthrough_auth
            else None
        )
        local_is_self_hosted = cfg.is_local_tier_self_hosted()

        def _key_for_tier(tier: Tier) -> str | None:
            # Never forward a client's cloud API key to a localhost/Ollama server.
            if tier == Tier.LOCAL and local_is_self_hosted:
                return None
            return passthrough_key

        def _compute_cost_and_savings(
            *,
            model: str,
            tier: Tier,
            prompt_tokens: int,
            completion_tokens: int,
            cache_hit: bool,
        ) -> tuple[float, float, int]:
            if cache_hit:
                actual_cost = 0.0
            else:
                actual_cost = estimate_cost_usd(
                    model=model,
                    tier=tier,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    default_input_per_1m=cfg.frontier_default_input_cost_per_1m,
                    default_output_per_1m=cfg.frontier_default_output_cost_per_1m,
                    is_local_endpoint=(tier == Tier.LOCAL and local_is_self_hosted),
                )
            savings = estimate_savings_usd(
                baseline_model=cfg.frontier_default_model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                actual_cost_usd=actual_cost,
                default_input_per_1m=cfg.frontier_default_input_cost_per_1m,
                default_output_per_1m=cfg.frontier_default_output_cost_per_1m,
            )
            saved_tokens = (
                (prompt_tokens + completion_tokens)
                if (cache_hit or tier == Tier.LOCAL)
                else 0
            )
            return actual_cost, savings, saved_tokens
        decision, prompt_bucket = await resolve_routing_decision(
            body=body,
            header_tier=header_tier,
            query_tier=query_tier,
            default_mode=cfg.default_routing_mode,
            router=smart_router,
            bandit=bandit,
        )
        primary_tier = decision.tier
        effective_body = normalize_auto_model(body)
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

        if not effective_body.stream:
            cache_eligible = cache_enabled and effective_body.temperature == 0.0
            resolved_model = effective_body.model or (
                cfg.local_default_model
                if primary_tier == Tier.LOCAL
                else cfg.frontier_default_model
            )
            cache_key = (
                build_cache_key(
                    tier=primary_tier,
                    resolved_model=resolved_model,
                    request=effective_body,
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
                    _, saved_usd, saved_tokens = _compute_cost_and_savings(
                        model=cached.model,
                        tier=cached.tier,
                        prompt_tokens=cached.prompt_tokens,
                        completion_tokens=cached.completion_tokens,
                        cache_hit=True,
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
                            estimated_savings_usd=saved_usd,
                            saved_frontier_tokens=saved_tokens,
                            status_code=200,
                            cache_hit=True,
                            fallback_used=False,
                            route_reason=decision.reason,
                            request_id=request_id,
                            prompt_bucket=prompt_bucket,
                        )
                    )
                    return JSONResponse(
                        content=cached.payload,
                        status_code=200,
                        headers={
                            "x-routegate-request-id": request_id,
                            "x-routegate-cache": "HIT",
                            "x-routegate-tier-used": cached.tier.value,
                            "x-routegate-route-reason": decision.reason,
                            "x-routegate-route-score": str(decision.score),
                        },
                    )

            active_tier = primary_tier
            fallback_used = False
            result = await providers[active_tier].chat_completion(
                effective_body,
                api_key_override=_key_for_tier(active_tier),
            )

            if fallback_enabled and result.status_code in FALLBACK_STATUS_CODES:
                active_tier = opposite_tier(primary_tier)
                fallback_used = True
                fallback_body = effective_body.model_copy(update={"model": None})
                result = await providers[active_tier].chat_completion(
                    fallback_body,
                    api_key_override=_key_for_tier(active_tier),
                )

            cost_usd, saved_usd, saved_tokens = _compute_cost_and_savings(
                model=result.model,
                tier=active_tier,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                cache_hit=False,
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
                    estimated_savings_usd=saved_usd,
                    saved_frontier_tokens=saved_tokens,
                    status_code=result.status_code,
                    cache_hit=False,
                    fallback_used=fallback_used,
                    route_reason=decision.reason,
                    request_id=request_id,
                    prompt_bucket=prompt_bucket,
                )
            )

            response_headers: dict[str, str] = {
                "x-routegate-request-id": request_id,
                "x-routegate-tier-used": active_tier.value,
                "x-routegate-route-reason": decision.reason,
                "x-routegate-route-score": str(decision.score),
            }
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
        opened = await providers[active_tier].stream_chat_completion(
            effective_body,
            api_key_override=_key_for_tier(active_tier),
        )

        if (
            opened.stream is None
            and fallback_enabled
            and opened.status_code in FALLBACK_STATUS_CODES
        ):
            active_tier = opposite_tier(primary_tier)
            fallback_used = True
            fallback_body = effective_body.model_copy(update={"model": None})
            opened = await providers[active_tier].stream_chat_completion(
                fallback_body,
                api_key_override=_key_for_tier(active_tier),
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
                    route_reason=decision.reason,
                    request_id=request_id,
                    prompt_bucket=prompt_bucket,
                )
            )
            error_headers: dict[str, str] = {
                "x-routegate-request-id": request_id,
                "x-routegate-tier-used": active_tier.value,
                "x-routegate-route-reason": decision.reason,
                "x-routegate-route-score": str(decision.score),
            }
            if fallback_used:
                error_headers["x-routegate-fallback"] = "true"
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
                cost_usd, saved_usd, saved_tokens = _compute_cost_and_savings(
                    model=metrics.model,
                    tier=active_tier,
                    prompt_tokens=metrics.prompt_tokens,
                    completion_tokens=metrics.completion_tokens,
                    cache_hit=False,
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
                        estimated_savings_usd=saved_usd,
                        saved_frontier_tokens=saved_tokens,
                        status_code=metrics.status_code,
                        cache_hit=False,
                        fallback_used=fallback_used,
                        route_reason=decision.reason,
                        request_id=request_id,
                        prompt_bucket=prompt_bucket,
                    )
                )

        stream_headers = {
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "x-routegate-request-id": request_id,
            "x-routegate-tier-used": active_tier.value,
            "x-routegate-route-reason": decision.reason,
            "x-routegate-route-score": str(decision.score),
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
