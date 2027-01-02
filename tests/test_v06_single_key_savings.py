"""Tests for RouteGate v0.6: cloud Tier 1 pricing, single-key fallback, pass-through auth & money saved."""

import json
from pathlib import Path

import httpx
import pytest

from routegate.cache import ResponseCache
from routegate.config import Settings
from routegate.main import create_app
from routegate.providers import FrontierProvider, LocalProvider
from routegate.routing import ContextualBanditRouter
from routegate.schemas import Tier
from routegate.telemetry import (
    TelemetryLogger,
    estimate_cost_usd,
    estimate_savings_usd,
    is_local_url,
)

from .conftest import make_completion_payload


def test_is_local_url_distinguishes_localhost_from_cloud() -> None:
    assert is_local_url("http://localhost:11434/v1") is True
    assert is_local_url("http://127.0.0.1:11434/v1") is True
    assert is_local_url("http://host.docker.internal:11434/v1") is True
    assert is_local_url("https://api.openai.com/v1") is False
    assert is_local_url("https://generativelanguage.googleapis.com/v1beta/openai") is False
    assert is_local_url("https://openrouter.ai/api/v1") is False


def test_cloud_tier1_pricing_and_savings_math() -> None:
    # Single-key company: Tier 1 = gpt-4o-mini on cloud, Frontier = gpt-4o
    actual_cost = estimate_cost_usd(
        model="gpt-4o-mini",
        tier=Tier.LOCAL,
        prompt_tokens=1_000_000,
        completion_tokens=1_000_000,
        is_local_endpoint=False,
    )
    # gpt-4o-mini: $0.15 + $0.60 = $0.75
    assert actual_cost == pytest.approx(0.75)

    # gpt-4o baseline: $2.50 + $10.00 = $12.50 -> saved = $11.75
    saved = estimate_savings_usd(
        baseline_model="gpt-4o",
        prompt_tokens=1_000_000,
        completion_tokens=1_000_000,
        actual_cost_usd=actual_cost,
    )
    assert saved == pytest.approx(11.75)


async def test_single_key_cloud_tier1_reuses_frontier_key_and_tracks_savings(
    tmp_path: Path,
) -> None:
    captured_auth: list[str | None] = []

    def cloud_handler(request: httpx.Request) -> httpx.Response:
        captured_auth.append(request.headers.get("authorization"))
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json=make_completion_payload(
                model=body["model"],
                content="cheap cloud reply",
                prompt_tokens=100_000,
                completion_tokens=100_000,
            ),
        )

    # Single API key setup: LOCAL_API_KEY is empty, LOCAL_BASE_URL is cloud OpenAI
    cfg = Settings(
        local_base_url="https://api.openai.com/v1",
        local_default_model="gpt-4o-mini",
        local_api_key="",
        frontier_base_url="https://api.openai.com/v1",
        frontier_default_model="gpt-4o",
        frontier_api_key="sk-single-company-key",
        routegate_db_path=str(tmp_path / "single_key.db"),
    )

    assert cfg.is_local_tier_self_hosted() is False
    assert cfg.effective_local_api_key() == "sk-single-company-key"

    local_client = httpx.AsyncClient(transport=httpx.MockTransport(cloud_handler))
    frontier_client = httpx.AsyncClient(transport=httpx.MockTransport(cloud_handler))
    telemetry = TelemetryLogger(cfg.routegate_db_path)
    cache = ResponseCache(cfg.routegate_db_path)
    bandit = ContextualBanditRouter(cfg.routegate_db_path)
    await telemetry.initialize()
    await cache.initialize()
    await bandit.initialize()

    app = create_app(
        settings=cfg,
        local_provider=LocalProvider(cfg, client=local_client),
        frontier_provider=FrontierProvider(cfg, client=frontier_client),
        telemetry_logger=telemetry,
        response_cache=cache,
        bandit_router=bandit,
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as api_client:
            # Simple prompt -> auto-routed to Tier 1 (gpt-4o-mini) using FRONTIER_API_KEY
            resp = await api_client.post(
                "/v1/chat/completions",
                json={"model": "auto", "messages": [{"role": "user", "content": "Hi!"}]},
            )
            assert resp.status_code == 200
            assert captured_auth == ["Bearer sk-single-company-key"]

            stats = (await api_client.get("/v1/stats")).json()
            # 100k in + 100k out on gpt-4o-mini = $0.075; on gpt-4o = $1.25 -> saved $1.175 (94.0%)
            assert stats["total_cost_usd"] == pytest.approx(0.075)
            assert stats["total_savings_usd"] == pytest.approx(1.175)
            assert stats["total_saved_frontier_tokens"] == 200_000
            assert stats["savings_pct"] == pytest.approx(94.0)

            dash = await api_client.get("/dashboard")
            assert dash.status_code == 200
            assert "Est. Money Saved" in dash.text
    finally:
        await local_client.aclose()
        await frontier_client.aclose()
        await bandit.close()
        await cache.close()
        await telemetry.close()


async def test_client_passthrough_auth_forwards_to_cloud_but_not_localhost(
    tmp_path: Path,
) -> None:
    local_auth_seen: list[str | None] = []
    frontier_auth_seen: list[str | None] = []

    def local_handler(request: httpx.Request) -> httpx.Response:
        local_auth_seen.append(request.headers.get("authorization"))
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json=make_completion_payload(model=body["model"], content="ollama reply"),
        )

    def frontier_handler(request: httpx.Request) -> httpx.Response:
        frontier_auth_seen.append(request.headers.get("authorization"))
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json=make_completion_payload(model=body["model"], content="cloud reply"),
        )

    # Server stores NO API key in .env; client passes its own Bearer key
    cfg = Settings(
        local_base_url="http://localhost:11434/v1",
        local_default_model="qwen2.5:3b",
        local_api_key="",
        frontier_base_url="https://api.openai.com/v1",
        frontier_default_model="gpt-4o",
        frontier_api_key="",
        routegate_db_path=str(tmp_path / "passthrough.db"),
    )

    local_client = httpx.AsyncClient(transport=httpx.MockTransport(local_handler))
    frontier_client = httpx.AsyncClient(
        transport=httpx.MockTransport(frontier_handler)
    )
    telemetry = TelemetryLogger(cfg.routegate_db_path)
    cache = ResponseCache(cfg.routegate_db_path)
    bandit = ContextualBanditRouter(cfg.routegate_db_path)
    await telemetry.initialize()
    await cache.initialize()
    await bandit.initialize()

    app = create_app(
        settings=cfg,
        local_provider=LocalProvider(cfg, client=local_client),
        frontier_provider=FrontierProvider(cfg, client=frontier_client),
        telemetry_logger=telemetry,
        response_cache=cache,
        bandit_router=bandit,
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as api_client:
            # 1) Frontier call forwards client's Bearer token
            r_cloud = await api_client.post(
                "/v1/chat/completions",
                headers={
                    "Authorization": "Bearer sk-client-passthrough-123",
                    "x-routegate-tier": "frontier",
                },
                json={"model": "auto", "messages": [{"role": "user", "content": "Hello"}]},
            )
            assert r_cloud.status_code == 200
            assert frontier_auth_seen == ["Bearer sk-client-passthrough-123"]

            # 2) Localhost Ollama call does NOT leak client's cloud Bearer token
            r_local = await api_client.post(
                "/v1/chat/completions",
                headers={
                    "Authorization": "Bearer sk-client-passthrough-123",
                    "x-routegate-tier": "local",
                },
                json={"model": "auto", "messages": [{"role": "user", "content": "Hello"}]},
            )
            assert r_local.status_code == 200
            assert local_auth_seen == [None]
    finally:
        await local_client.aclose()
        await frontier_client.aclose()
        await bandit.close()
        await cache.close()
        await telemetry.close()
