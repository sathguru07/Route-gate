"""Unit and API tests for RouteGate v0.3 Automatic Smart Routing."""

import json

import httpx

from routegate.cache import ResponseCache
from routegate.config import Settings
from routegate.main import create_app
from routegate.providers import FrontierProvider, LocalProvider
from routegate.routing import HeuristicRouter
from routegate.schemas import ChatCompletionRequest, ChatMessage, Tier
from routegate.telemetry import TelemetryLogger

from .conftest import make_completion_payload


def test_heuristic_router_simple_prompt_picks_local() -> None:
    router = HeuristicRouter(frontier_threshold=0.5)
    req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="What is the capital of France?")]
    )
    decision = router.decide(req)
    assert decision.tier == Tier.LOCAL
    assert decision.score < 0.5
    assert decision.reason.startswith("auto:local")


def test_heuristic_router_code_and_debugging_picks_frontier() -> None:
    router = HeuristicRouter(frontier_threshold=0.5)
    req = ChatCompletionRequest(
        messages=[
            ChatMessage(
                role="user",
                content=(
                    "Please debug and optimize this Python algorithm:\n"
                    "```python\ndef fib(n): return n if n < 2 else fib(n-1) + fib(n-2)\n```"
                ),
            )
        ]
    )
    decision = router.decide(req)
    assert decision.tier == Tier.FRONTIER
    assert decision.score >= 0.5
    assert "code_detected" in decision.signals
    assert "reasoning_keywords" in decision.signals


def test_heuristic_router_multimodal_picks_frontier() -> None:
    router = HeuristicRouter(frontier_threshold=0.5)
    req = ChatCompletionRequest(
        messages=[
            ChatMessage(
                role="user",
                content=[
                    {"type": "text", "text": "Describe this screenshot"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                ],
            )
        ]
    )
    decision = router.decide(req)
    assert decision.tier == Tier.FRONTIER
    assert "multimodal_input" in decision.signals


def test_heuristic_router_tools_and_structured_output_picks_frontier() -> None:
    router = HeuristicRouter(frontier_threshold=0.5)
    req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Get the weather")],
        tools=[{"type": "function", "function": {"name": "get_weather"}}],
        response_format={"type": "json_schema", "json_schema": {"name": "weather"}},
    )
    decision = router.decide(req)
    assert decision.tier == Tier.FRONTIER
    assert "tools_requested" in decision.signals
    assert "structured_output" in decision.signals


async def test_api_auto_routes_simple_to_local_and_complex_to_frontier(
    test_settings: Settings,
) -> None:
    hits: list[tuple[str, str]] = []

    def local_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        hits.append(("local", body["model"]))
        return httpx.Response(
            200,
            json=make_completion_payload(model=body["model"], content="local ok"),
        )

    def frontier_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        hits.append(("frontier", body["model"]))
        return httpx.Response(
            200,
            json=make_completion_payload(model=body["model"], content="frontier ok"),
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
            # 1) Simple prompt with model="auto" and no header -> auto-routed to local
            r_simple = await api_client.post(
                "/v1/chat/completions",
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Say hello!"}],
                },
            )
            assert r_simple.status_code == 200
            assert r_simple.headers["x-routegate-tier-used"] == "local"
            assert r_simple.headers["x-routegate-route-reason"].startswith("auto:local")

            # 2) Complex prompt with model="auto" and no header -> auto-routed to frontier
            r_complex = await api_client.post(
                "/v1/chat/completions",
                json={
                    "model": "auto",
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                "Refactor and optimize this SQL query step by step:\n"
                                "```sql\nSELECT * FROM orders JOIN users ON users.id = orders.user_id;\n```"
                            ),
                        }
                    ],
                },
            )
            assert r_complex.status_code == 200
            assert r_complex.headers["x-routegate-tier-used"] == "frontier"
            assert r_complex.headers["x-routegate-route-reason"].startswith(
                "auto:frontier"
            )

            # 3) Explicit header still overrides smart router
            r_override = await api_client.post(
                "/v1/chat/completions",
                headers={"x-routegate-tier": "local"},
                json={
                    "model": "auto",
                    "messages": [
                        {
                            "role": "user",
                            "content": "Debug this algorithm:\n```python\ndef f(x): return x\n```",
                        }
                    ],
                },
            )
            assert r_override.status_code == 200
            assert r_override.headers["x-routegate-tier-used"] == "local"
            assert r_override.headers["x-routegate-route-reason"] == "explicit:local"

            # 4) Dry-run preview endpoint does not call upstream providers
            r_preview = await api_client.post(
                "/v1/route/preview",
                json={
                    "model": "auto",
                    "messages": [
                        {
                            "role": "user",
                            "content": "Architect a distributed system design with trade-offs and prove its complexity:\n```python\ndef node(): pass\n```",
                        }
                    ],
                },
            )
            assert r_preview.status_code == 200
            preview = r_preview.json()
            assert preview["tier"] == "frontier"
            assert preview["score"] >= 0.5

        assert hits == [
            ("local", "llama3.2"),
            ("frontier", "gpt-4o-mini"),
            ("local", "llama3.2"),
        ]

        rows = await telemetry.fetch_recent(limit=10)
        assert len(rows) == 3
        assert rows[0]["route_reason"] == "explicit:local"
        assert rows[1]["route_reason"].startswith("auto:frontier")
        assert rows[2]["route_reason"].startswith("auto:local")
    finally:
        await local_client.aclose()
        await frontier_client.aclose()
        await cache.close()
        await telemetry.close()
