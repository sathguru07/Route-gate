"""Unit and API tests for RouteGate v0.2 (health, stats, caching, fallback, migration)."""

import json
import sqlite3
from pathlib import Path

import httpx
import pytest

from routegate import __version__
from routegate.cache import ResponseCache
from routegate.config import Settings
from routegate.main import create_app
from routegate.providers import FrontierProvider, LocalProvider
from routegate.telemetry import TelemetryLogger

from .conftest import make_completion_payload, make_sse_body


async def test_health_and_empty_stats(test_settings: Settings) -> None:
    telemetry = TelemetryLogger(test_settings.routegate_db_path)
    cache = ResponseCache(test_settings.routegate_db_path)
    await telemetry.initialize()
    await cache.initialize()

    app = create_app(
        settings=test_settings,
        telemetry_logger=telemetry,
        response_cache=cache,
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as api_client:
            health = await api_client.get("/health")
            assert health.status_code == 200
            assert health.json() == {"status": "ok", "version": __version__}

            stats = await api_client.get("/v1/stats")
            assert stats.status_code == 200
            data = stats.json()
            assert data["total_requests"] == 0
            assert data["avg_ttft_ms"] is None
            assert data["total_cost_usd"] == 0.0
    finally:
        await cache.close()
        await telemetry.close()


async def test_exact_match_cache_hit_miss_and_bypass(
    test_settings: Settings,
) -> None:
    upstream_calls = 0

    def frontier_handler(request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json=make_completion_payload(
                model=body["model"],
                content=f"call #{upstream_calls}",
                prompt_tokens=1000,
                completion_tokens=500,
            ),
        )

    local_client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(500))
    )
    frontier_client = httpx.AsyncClient(
        transport=httpx.MockTransport(frontier_handler)
    )
    telemetry = TelemetryLogger(test_settings.routegate_db_path)
    cache = ResponseCache(test_settings.routegate_db_path, ttl_seconds=300)
    await telemetry.initialize()
    await cache.initialize()

    app = create_app(
        settings=test_settings,
        local_provider=LocalProvider(test_settings, client=local_client),
        frontier_provider=FrontierProvider(test_settings, client=frontier_client),
        telemetry_logger=telemetry,
        response_cache=cache,
    )

    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "What is 2+2?"}],
        "temperature": 0,
    }

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as api_client:
            # 1st call -> MISS
            r1 = await api_client.post(
                "/v1/chat/completions",
                headers={"x-routegate-tier": "frontier"},
                json=payload,
            )
            assert r1.status_code == 200
            assert r1.headers.get("x-routegate-cache") == "MISS"
            assert r1.json()["choices"][0]["message"]["content"] == "call #1"
            assert upstream_calls == 1

            # 2nd identical call -> HIT (upstream not called)
            r2 = await api_client.post(
                "/v1/chat/completions",
                headers={"x-routegate-tier": "frontier"},
                json=payload,
            )
            assert r2.status_code == 200
            assert r2.headers.get("x-routegate-cache") == "HIT"
            assert r2.json()["choices"][0]["message"]["content"] == "call #1"
            assert upstream_calls == 1

            # 3rd call with cache bypass -> calls upstream again
            r3 = await api_client.post(
                "/v1/chat/completions",
                headers={
                    "x-routegate-tier": "frontier",
                    "x-routegate-cache": "false",
                },
                json=payload,
            )
            assert r3.status_code == 200
            assert "x-routegate-cache" not in r3.headers
            assert r3.json()["choices"][0]["message"]["content"] == "call #2"
            assert upstream_calls == 2

            # Verify /v1/stats reflects 3 requests, 1 cache hit, cost of 2 upstream calls
            stats = (await api_client.get("/v1/stats")).json()
            assert stats["total_requests"] == 3
            assert stats["frontier_requests"] == 3
            assert stats["cache_hits"] == 1
            assert stats["total_cost_usd"] == pytest.approx(0.0009)
    finally:
        await local_client.aclose()
        await frontier_client.aclose()
        await cache.close()
        await telemetry.close()


async def test_fallback_local_to_frontier_on_502(
    test_settings: Settings,
) -> None:
    def local_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("local down", request=request)

    def frontier_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        # Fallback resets model to frontier_default_model ("gpt-4o-mini")
        assert body["model"] == "gpt-4o-mini"
        return httpx.Response(
            200,
            json=make_completion_payload(
                model=body["model"],
                content="rescued by frontier",
                prompt_tokens=100,
                completion_tokens=50,
            ),
        )

    local_client = httpx.AsyncClient(transport=httpx.MockTransport(local_handler))
    frontier_client = httpx.AsyncClient(
        transport=httpx.MockTransport(frontier_handler)
    )
    telemetry = TelemetryLogger(test_settings.routegate_db_path)
    cache = ResponseCache(test_settings.routegate_db_path)
    await telemetry.initialize()
    await cache.initialize()

    app = create_app(
        settings=test_settings,
        local_provider=LocalProvider(test_settings, client=local_client),
        frontier_provider=FrontierProvider(test_settings, client=frontier_client),
        telemetry_logger=telemetry,
        response_cache=cache,
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as api_client:
            resp = await api_client.post(
                "/v1/chat/completions",
                headers={"x-routegate-fallback": "true"},
                json={
                    "model": "llama3.2",
                    "messages": [{"role": "user", "content": "Help"}],
                },
            )

            assert resp.status_code == 200
            assert resp.headers.get("x-routegate-fallback") == "true"
            assert resp.json()["choices"][0]["message"]["content"] == "rescued by frontier"

            stats = (await api_client.get("/v1/stats")).json()
            assert stats["total_requests"] == 1
            assert stats["frontier_requests"] == 1
            assert stats["fallback_count"] == 1
            assert stats["error_requests"] == 0
    finally:
        await local_client.aclose()
        await frontier_client.aclose()
        await cache.close()
        await telemetry.close()


async def test_streaming_fallback_frontier_429_to_local(
    test_settings: Settings,
) -> None:
    def frontier_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "rate limited"}})

    def local_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "llama3.2"
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=make_sse_body(model=body["model"], tokens=["Local", " rescue"]),
        )

    local_client = httpx.AsyncClient(transport=httpx.MockTransport(local_handler))
    frontier_client = httpx.AsyncClient(
        transport=httpx.MockTransport(frontier_handler)
    )
    telemetry = TelemetryLogger(test_settings.routegate_db_path)
    cache = ResponseCache(test_settings.routegate_db_path)
    await telemetry.initialize()
    await cache.initialize()

    app = create_app(
        settings=test_settings,
        local_provider=LocalProvider(test_settings, client=local_client),
        frontier_provider=FrontierProvider(test_settings, client=frontier_client),
        telemetry_logger=telemetry,
        response_cache=cache,
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as api_client:
            resp = await api_client.post(
                "/v1/chat/completions",
                headers={
                    "x-routegate-tier": "frontier",
                    "x-routegate-fallback": "true",
                },
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Stream fallback"}],
                    "stream": True,
                },
            )

            assert resp.status_code == 200
            assert resp.headers.get("x-routegate-fallback") == "true"
            assert "Local" in resp.text
            assert " rescue" in resp.text

            rows = await telemetry.fetch_recent()
            assert len(rows) == 1
            assert rows[0]["tier"] == "local"
            assert rows[0]["fallback_used"] == 1
            assert rows[0]["status_code"] == 200
    finally:
        await local_client.aclose()
        await frontier_client.aclose()
        await cache.close()
        await telemetry.close()


async def test_v01_sqlite_db_auto_migrates_to_v02(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy_v01.db"
    # Create an old v0.1 table without cache_hit / fallback_used
    conn = sqlite3.connect(db_file)
    conn.execute(
        """
        CREATE TABLE requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            model TEXT NOT NULL,
            tier TEXT NOT NULL,
            ttft_ms REAL,
            total_latency_ms REAL NOT NULL,
            prompt_tokens INTEGER NOT NULL,
            completion_tokens INTEGER NOT NULL,
            estimated_cost_usd REAL NOT NULL,
            status_code INTEGER NOT NULL
        );
        """
    )
    conn.execute(
        """
        INSERT INTO requests (
            timestamp, model, tier, ttft_ms, total_latency_ms,
            prompt_tokens, completion_tokens, estimated_cost_usd, status_code
        ) VALUES ('2026-12-25T00:00:00+00:00', 'llama3.2', 'local', 10.0, 20.0, 5, 5, 0.0, 200);
        """
    )
    conn.commit()
    conn.close()

    logger = TelemetryLogger(db_file)
    await logger.initialize()
    try:
        stats = await logger.get_stats()
        assert stats.total_requests == 1
        assert stats.local_requests == 1
        assert stats.cache_hits == 0
        assert stats.fallback_count == 0
    finally:
        await logger.close()
