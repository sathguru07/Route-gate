"""Unit and API tests for RouteGate v0.4 Feedback Loop & Contextual Bandit Router."""

import json
from pathlib import Path

import httpx
import pytest

from routegate.cache import ResponseCache
from routegate.config import Settings
from routegate.main import create_app
from routegate.providers import FrontierProvider, LocalProvider
from routegate.routing import ContextualBanditRouter, score_to_bucket
from routegate.schemas import ChatCompletionRequest, ChatMessage, Tier
from routegate.telemetry import TelemetryLogger

from .conftest import make_completion_payload


def test_score_to_bucket_boundaries() -> None:
    assert score_to_bucket(0.0) == "low"
    assert score_to_bucket(0.29) == "low"
    assert score_to_bucket(0.30) == "medium"
    assert score_to_bucket(0.64) == "medium"
    assert score_to_bucket(0.65) == "high"
    assert score_to_bucket(1.0) == "high"


async def test_bandit_explores_both_arms_then_exploits_winner(
    tmp_path: Path,
) -> None:
    bandit = ContextualBanditRouter(
        tmp_path / "bandit.db",
        exploration_c=0.5,
        cost_penalty=0.15,
    )
    await bandit.initialize()

    simple_req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Hi there")]
    )

    try:
        # 1st pull (cold start): low bucket starts with heuristic choice (local)
        d1 = await bandit.decide(simple_req)
        assert d1.tier == Tier.LOCAL
        assert "cold_start" in d1.reason
        await bandit.update(bucket="low", tier=Tier.LOCAL, quality_score=1.0)

        # 2nd pull: frontier hasn't been tried yet -> explores frontier
        d2 = await bandit.decide(simple_req)
        assert d2.tier == Tier.FRONTIER
        assert "explore_unseen" in d2.reason
        # Frontier also gets 1.0 quality, minus 0.15 cost penalty = 0.85 effective reward
        await bandit.update(bucket="low", tier=Tier.FRONTIER, quality_score=1.0)

        # 3rd pull: both arms tried equally (1 pull each), local has 1.0 vs frontier 0.85 -> local wins!
        d3 = await bandit.decide(simple_req)
        assert d3.tier == Tier.LOCAL
        assert "ucb=" in d3.reason
    finally:
        await bandit.close()


async def test_bandit_learns_to_escalate_when_local_fails_quality(
    tmp_path: Path,
) -> None:
    bandit = ContextualBanditRouter(
        tmp_path / "bandit_escalate.db",
        exploration_c=0.2,
        cost_penalty=0.15,
    )
    await bandit.initialize()

    # Low-complexity prompt, but pretend local gave bad answers (0.0) and frontier gave great answers (1.0)
    req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Translate this idiom")]
    )

    try:
        for _ in range(5):
            await bandit.update(bucket="low", tier=Tier.LOCAL, quality_score=0.0)
            await bandit.update(bucket="low", tier=Tier.FRONTIER, quality_score=1.0)

        decision = await bandit.decide(req)
        assert decision.tier == Tier.FRONTIER
    finally:
        await bandit.close()


async def test_api_feedback_loop_updates_bandit_and_telemetry(
    test_settings: Settings,
) -> None:
    def local_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json=make_completion_payload(model=body["model"], content="local answer"),
        )

    def frontier_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json=make_completion_payload(model=body["model"], content="frontier answer"),
        )

    local_client = httpx.AsyncClient(transport=httpx.MockTransport(local_handler))
    frontier_client = httpx.AsyncClient(
        transport=httpx.MockTransport(frontier_handler)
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
            # 1) Call completions with bandit routing
            resp = await api_client.post(
                "/v1/chat/completions",
                headers={"x-routegate-tier": "bandit"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Hello!"}],
                },
            )
            assert resp.status_code == 200
            request_id = resp.headers.get("x-routegate-request-id")
            assert request_id
            assert resp.headers["x-routegate-tier-used"] == "local"

            # 2) Submit positive feedback for that request_id
            fb = await api_client.post(
                "/v1/feedback",
                json={"request_id": request_id, "score": 1.0},
            )
            assert fb.status_code == 200
            fb_data = fb.json()
            assert fb_data["request_id"] == request_id
            assert fb_data["tier"] == "local"
            assert fb_data["bucket"] == "low"
            assert fb_data["arm_stats"]["pulls"] == 1
            assert fb_data["arm_stats"]["mean_reward"] == pytest.approx(1.0)

            # 3) Unknown request_id returns 404
            fb_missing = await api_client.post(
                "/v1/feedback",
                json={"request_id": "nonexistent-id", "score": 0.5},
            )
            assert fb_missing.status_code == 404

            # 4) Inspect /v1/bandit/stats
            arms_resp = await api_client.get("/v1/bandit/stats")
            assert arms_resp.status_code == 200
            arms = arms_resp.json()
            assert len(arms) == 6  # 3 buckets x 2 tiers
            low_local = next(
                a for a in arms if a["bucket"] == "low" and a["tier"] == "local"
            )
            assert low_local["pulls"] == 1
            assert low_local["mean_reward"] == pytest.approx(1.0)

            # 5) Next bandit call on same low bucket explores frontier
            resp2 = await api_client.post(
                "/v1/chat/completions",
                headers={"x-routegate-tier": "bandit"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Hello again!"}],
                },
            )
            assert resp2.status_code == 200
            assert resp2.headers["x-routegate-tier-used"] == "frontier"

        rows = await telemetry.fetch_recent(limit=10)
        rated_row = next(r for r in rows if r["request_id"] == request_id)
        assert rated_row["feedback_score"] == pytest.approx(1.0)
    finally:
        await local_client.aclose()
        await frontier_client.aclose()
        await bandit.close()
        await cache.close()
        await telemetry.close()
