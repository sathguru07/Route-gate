"""Unit tests for telemetry cost estimation and SQLite persistence."""

from pathlib import Path

import pytest

from routegate.schemas import Tier
from routegate.telemetry import (
    TelemetryLogger,
    TelemetryRecord,
    estimate_cost_usd,
)


def test_estimate_cost_local_is_always_zero() -> None:
    cost = estimate_cost_usd(
        model="llama3.2",
        tier=Tier.LOCAL,
        prompt_tokens=10_000,
        completion_tokens=5_000,
    )
    assert cost == 0.0


def test_estimate_cost_known_frontier_model() -> None:
    # gpt-4o-mini: $0.15 / 1M input, $0.60 / 1M output
    cost = estimate_cost_usd(
        model="gpt-4o-mini",
        tier=Tier.FRONTIER,
        prompt_tokens=1_000_000,
        completion_tokens=500_000,
    )
    assert cost == pytest.approx(0.45)


def test_estimate_cost_prefix_match_frontier_model() -> None:
    # Should match "gpt-4o-mini" (not "gpt-4o")
    cost = estimate_cost_usd(
        model="gpt-4o-mini-2024-07-18",
        tier=Tier.FRONTIER,
        prompt_tokens=1_000_000,
        completion_tokens=0,
    )
    assert cost == pytest.approx(0.15)


def test_estimate_cost_unknown_model_uses_fallback() -> None:
    cost = estimate_cost_usd(
        model="custom-frontier-v1",
        tier=Tier.FRONTIER,
        prompt_tokens=1_000_000,
        completion_tokens=1_000_000,
        default_input_per_1m=1.0,
        default_output_per_1m=2.0,
    )
    assert cost == pytest.approx(3.0)


async def test_telemetry_logger_persists_all_fields(tmp_path: Path) -> None:
    db_file = tmp_path / "telemetry.db"
    logger = TelemetryLogger(db_file)
    await logger.initialize()

    try:
        record = TelemetryRecord(
            model="gpt-4o-mini",
            tier=Tier.FRONTIER,
            ttft_ms=120.5,
            total_latency_ms=450.25,
            prompt_tokens=100,
            completion_tokens=50,
            estimated_cost_usd=0.000045,
            status_code=200,
        )
        await logger.log(record)

        rows = await logger.fetch_recent(limit=10)
        assert len(rows) == 1
        row = rows[0]
        assert row["model"] == "gpt-4o-mini"
        assert row["tier"] == "frontier"
        assert row["ttft_ms"] == pytest.approx(120.5)
        assert row["total_latency_ms"] == pytest.approx(450.25)
        assert row["prompt_tokens"] == 100
        assert row["completion_tokens"] == 50
        assert row["estimated_cost_usd"] == pytest.approx(0.000045)
        assert row["status_code"] == 200
        assert row["timestamp"]
    finally:
        await logger.close()
