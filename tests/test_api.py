"""End-to-end API tests for POST /v1/chat/completions routing, streaming & telemetry."""

import json

import httpx
import pytest

from routegate.config import Settings
from routegate.main import create_app
from routegate.providers import FrontierProvider, LocalProvider
from routegate.telemetry import TelemetryLogger
from .conftest import make_completion_payload, make_sse_body


async def test_default_routes_to_local_and_logs_telemetry(
    test_settings: Settings,
) -> None:
    local_called = False
    frontier_called = False

    def local_handler(request: httpx.Request) -> httpx.Response:
        nonlocal local_called
        local_called = True
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json=make_completion_payload(
                model=body["model"],
                content="local reply",
                prompt_tokens=15,
                completion_tokens=6,
            ),
        )

    def frontier_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal frontier_called
        frontier_called = True
        return httpx.Response(500, json={"error": "should not be called"})

    local_client = httpx.AsyncClient(transport=httpx.MockTransport(local_handler))
    frontier_client = httpx.AsyncClient(
        transport=httpx.MockTransport(frontier_handler)
    )
    telemetry = TelemetryLogger(test_settings.routegate_db_path)
    await telemetry.initialize()

    app = create_app(
        settings=test_settings,
        local_provider=LocalProvider(test_settings, client=local_client),
        frontier_provider=FrontierProvider(test_settings, client=frontier_client),
        telemetry_logger=telemetry,
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as api_client:
            resp = await api_client.post(
                "/v1/chat/completions",
                json={
                    "model": "llama3.2",
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )

        assert resp.status_code == 200
        assert resp.json()["choices"][0]["message"]["content"] == "local reply"
        assert local_called is True
        assert frontier_called is False

        rows = await telemetry.fetch_recent()
        assert len(rows) == 1
        assert rows[0]["tier"] == "local"
        assert rows[0]["model"] == "llama3.2"
        assert rows[0]["prompt_tokens"] == 15
        assert rows[0]["completion_tokens"] == 6
        assert rows[0]["estimated_cost_usd"] == 0.0
        assert rows[0]["status_code"] == 200
    finally:
        await local_client.aclose()
        await frontier_client.aclose()
        await telemetry.close()


@pytest.mark.parametrize("via", ["header", "query"])
async def test_frontier_routing_via_header_or_query(
    test_settings: Settings,
    via: str,
) -> None:
    def local_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "should not hit local"})

    def frontier_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json=make_completion_payload(
                model=body["model"],
                content="frontier reply",
                prompt_tokens=1000,
                completion_tokens=500,
            ),
        )

    local_client = httpx.AsyncClient(transport=httpx.MockTransport(local_handler))
    frontier_client = httpx.AsyncClient(
        transport=httpx.MockTransport(frontier_handler)
    )
    telemetry = TelemetryLogger(test_settings.routegate_db_path)
    await telemetry.initialize()

    app = create_app(
        settings=test_settings,
        local_provider=LocalProvider(test_settings, client=local_client),
        frontier_provider=FrontierProvider(test_settings, client=frontier_client),
        telemetry_logger=telemetry,
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as api_client:
            headers = {"x-routegate-tier": "frontier"} if via == "header" else {}
            params = {"x-routegate-tier": "frontier"} if via == "query" else {}
            resp = await api_client.post(
                "/v1/chat/completions",
                headers=headers,
                params=params,
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Hello frontier"}],
                },
            )

        assert resp.status_code == 200
        assert resp.json()["choices"][0]["message"]["content"] == "frontier reply"

        rows = await telemetry.fetch_recent()
        assert len(rows) == 1
        assert rows[0]["tier"] == "frontier"
        assert rows[0]["estimated_cost_usd"] == pytest.approx(0.00045)
    finally:
        await local_client.aclose()
        await frontier_client.aclose()
        await telemetry.close()


async def test_invalid_tier_returns_400(test_settings: Settings) -> None:
    telemetry = TelemetryLogger(test_settings.routegate_db_path)
    await telemetry.initialize()
    app = create_app(settings=test_settings, telemetry_logger=telemetry)

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as api_client:
            resp = await api_client.post(
                "/v1/chat/completions",
                headers={"x-routegate-tier": "ultra"},
                json={
                    "model": "llama3.2",
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )
        assert resp.status_code == 400
    finally:
        await telemetry.close()


async def test_sse_streaming_response_and_telemetry(
    test_settings: Settings,
) -> None:
    def frontier_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=make_sse_body(
                model=body["model"],
                tokens=["Hello", " SSE"],
                prompt_tokens=50,
                completion_tokens=10,
            ),
        )

    local_client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(500))
    )
    frontier_client = httpx.AsyncClient(
        transport=httpx.MockTransport(frontier_handler)
    )
    telemetry = TelemetryLogger(test_settings.routegate_db_path)
    await telemetry.initialize()

    app = create_app(
        settings=test_settings,
        local_provider=LocalProvider(test_settings, client=local_client),
        frontier_provider=FrontierProvider(test_settings, client=frontier_client),
        telemetry_logger=telemetry,
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as api_client:
            resp = await api_client.post(
                "/v1/chat/completions",
                headers={"x-routegate-tier": "frontier"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Stream me"}],
                    "stream": True,
                },
            )

        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        assert "Hello" in resp.text
        assert " SSE" in resp.text
        assert "data: [DONE]" in resp.text

        rows = await telemetry.fetch_recent()
        assert len(rows) == 1
        assert rows[0]["tier"] == "frontier"
        assert rows[0]["ttft_ms"] is not None
        assert rows[0]["total_latency_ms"] >= rows[0]["ttft_ms"]
        assert rows[0]["prompt_tokens"] == 50
        assert rows[0]["completion_tokens"] == 10
        assert rows[0]["status_code"] == 200
    finally:
        await local_client.aclose()
        await frontier_client.aclose()
        await telemetry.close()


async def test_streaming_upstream_error_propagates_status_and_logs(
    test_settings: Settings,
) -> None:
    def frontier_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={"error": {"message": "Rate limit exceeded"}},
        )

    local_client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(500))
    )
    frontier_client = httpx.AsyncClient(
        transport=httpx.MockTransport(frontier_handler)
    )
    telemetry = TelemetryLogger(test_settings.routegate_db_path)
    await telemetry.initialize()

    app = create_app(
        settings=test_settings,
        local_provider=LocalProvider(test_settings, client=local_client),
        frontier_provider=FrontierProvider(test_settings, client=frontier_client),
        telemetry_logger=telemetry,
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as api_client:
            resp = await api_client.post(
                "/v1/chat/completions",
                headers={"x-routegate-tier": "frontier"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Stream fail"}],
                    "stream": True,
                },
            )

        assert resp.status_code == 429
        assert resp.json()["error"]["message"] == "Rate limit exceeded"

        rows = await telemetry.fetch_recent()
        assert len(rows) == 1
        assert rows[0]["status_code"] == 429
        assert rows[0]["tier"] == "frontier"
    finally:
        await local_client.aclose()
        await frontier_client.aclose()
        await telemetry.close()
