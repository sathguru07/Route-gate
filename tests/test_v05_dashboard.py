"""Tests for RouteGate v0.5 Live Dashboard and /v1/requests endpoint."""

import json

import httpx

from routegate.cache import ResponseCache
from routegate.config import Settings
from routegate.main import create_app
from routegate.providers import FrontierProvider, LocalProvider
from routegate.routing import ContextualBanditRouter
from routegate.telemetry import TelemetryLogger

from .conftest import make_completion_payload


async def test_dashboard_serves_html(test_settings: Settings) -> None:
    telemetry = TelemetryLogger(test_settings.routegate_db_path)
    cache = ResponseCache(test_settings.routegate_db_path)
    bandit = ContextualBanditRouter(test_settings.routegate_db_path)
    await telemetry.initialize()
    await cache.initialize()
    await bandit.initialize()

    app = create_app(
        settings=test_settings,
        telemetry_logger=telemetry,
        response_cache=cache,
        bandit_router=bandit,
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as api_client:
            resp = await api_client.get("/dashboard")
            assert resp.status_code == 200
            assert "text/html" in resp.headers["content-type"]
            assert "RouteGate" in resp.text
            assert "/v1/route/preview" in resp.text
            assert "/v1/feedback" in resp.text
    finally:
        await bandit.close()
        await cache.close()
        await telemetry.close()


async def test_recent_requests_endpoint_returns_latest_and_validates_limit(
    test_settings: Settings,
) -> None:
    def local_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json=make_completion_payload(model=body["model"], content="ok"),
        )

    local_client = httpx.AsyncClient(transport=httpx.MockTransport(local_handler))
    frontier_client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(500))
    )
    telemetry = TelemetryLogger(test_settings.routegate_db_path)
    cache = ResponseCache(test_settings.routegate_db_path)
    bandit = ContextualBanditRouter(test_settings.routegate_db_path)
    await telemetry.initialize()
    await cache.initialize()
    await bandit.initialize()

    app = create_app(
        settings=test_settings,
        local_provider=LocalProvider(test_settings, client=local_client),
        frontier_provider=FrontierProvider(test_settings, client=frontier_client),
        telemetry_logger=telemetry,
        response_cache=cache,
        bandit_router=bandit,
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as api_client:
            for msg in ("First", "Second", "Third"):
                r = await api_client.post(
                    "/v1/chat/completions",
                    json={"model": "auto", "messages": [{"role": "user", "content": msg}]},
                )
                assert r.status_code == 200

            recent = await api_client.get("/v1/requests?limit=2")
            assert recent.status_code == 200
            rows = recent.json()
            assert len(rows) == 2
            assert rows[0]["id"] > rows[1]["id"]
            assert rows[0]["request_id"]

            bad = await api_client.get("/v1/requests?limit=0")
            assert bad.status_code == 422
    finally:
        await local_client.aclose()
        await frontier_client.aclose()
        await bandit.close()
        await cache.close()
        await telemetry.close()
