r"""Benchmark RouteGate cost savings vs. sending every prompt to a paid frontier API.

Usage:
    # Live run against your real .env providers (Ollama local + Gemini/OpenAI frontier):
    $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/benchmark_savings.py

    # Compare savings against a pricier baseline model (e.g. gpt-4o):
    $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/benchmark_savings.py --compare-model gpt-4o

    # Offline simulation (uses mock providers with realistic token counts):
    $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/benchmark_savings.py --mock
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

import httpx

from routegate.cache import ResponseCache
from routegate.config import Settings
from routegate.main import create_app
from routegate.providers import FrontierProvider, LocalProvider
from routegate.routing import ContextualBanditRouter
from routegate.schemas import Tier
from routegate.telemetry import TelemetryLogger, estimate_cost_usd

WORKLOAD: list[dict[str, Any]] = [
    # Simple factual / chat prompts (should route to local)
    {"label": "Greeting", "temp": 0.0, "prompt": "Hi! Introduce yourself in one sentence."},
    {"label": "Capital FAQ", "temp": 0.0, "prompt": "What is the capital of Japan?"},
    {"label": "Repeat FAQ (cache)", "temp": 0.0, "prompt": "What is the capital of Japan?"},
    {"label": "Unit conversion", "temp": 0.0, "prompt": "Convert 25 Celsius to Fahrenheit."},
    {"label": "Quick summary", "temp": 0.2, "prompt": "Explain what an API is in two simple sentences."},
    {"label": "Grammar fix", "temp": 0.0, "prompt": "Fix grammar: He go to school every days."},
    {"label": "Repeat Grammar (cache)", "temp": 0.0, "prompt": "Fix grammar: He go to school every days."},
    {"label": "Simple math", "temp": 0.0, "prompt": "What is 18 * 14?"},
    {"label": "Short definition", "temp": 0.0, "prompt": "What does HTTP 404 mean?"},
    {"label": "Simple translation", "temp": 0.0, "prompt": "Translate 'Good morning' into Spanish."},
    # Complex coding / reasoning / architecture prompts (should route to frontier)
    {
        "label": "SQL optimization",
        "temp": 0.0,
        "prompt": (
            "Debug and optimize this SQL query step by step:\n"
            "```sql\nSELECT * FROM orders o JOIN users u ON u.id = o.user_id WHERE o.status = 'open';\n```"
        ),
    },
    {
        "label": "Repeat SQL (cache)",
        "temp": 0.0,
        "prompt": (
            "Debug and optimize this SQL query step by step:\n"
            "```sql\nSELECT * FROM orders o JOIN users u ON u.id = o.user_id WHERE o.status = 'open';\n```"
        ),
    },
    {
        "label": "Python algorithm",
        "temp": 0.2,
        "prompt": (
            "Refactor and prove the time complexity of this Python algorithm:\n"
            "```python\ndef fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n```"
        ),
    },
    {
        "label": "System design",
        "temp": 0.2,
        "prompt": (
            "Architect a distributed rate limiter for a high-traffic API. "
            "Explain the trade-offs between token bucket and sliding window algorithms step by step, "
            "and include a Python code skeleton:\n```python\nclass RateLimiter:\n    pass\n```"
        ),
    },
    {
        "label": "Security audit",
        "temp": 0.0,
        "prompt": (
            "Perform a security audit on this login function and explain the root cause of each vulnerability:\n"
            "```python\ndef login(cursor, user, pw):\n    cursor.execute(f\"SELECT * FROM users WHERE u='{user}' AND p='{pw}'\")\n```"
        ),
    },
]


def _make_mock_client(tier_name: str) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        text = body["messages"][-1]["content"]
        prompt_tokens = max(12, len(str(text)) // 4)
        completion_tokens = 180 if tier_name == "frontier" else 65
        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-mock-{tier_name}",
                "object": "chat.completion",
                "created": 1735000000,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"[{tier_name} mock reply]"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            },
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def run_benchmark(*, use_mock: bool, compare_model: str | None) -> None:
    base_settings = Settings()
    baseline_model = compare_model or base_settings.frontier_default_model

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = str(Path(tmpdir) / "benchmark.db")
        cfg = base_settings.model_copy(
            update={
                "routegate_db_path": db_path,
                "default_routing_mode": "auto",
                "enable_cache": True,
                "enable_fallback": False,
            }
        )

        telemetry = TelemetryLogger(db_path)
        cache = ResponseCache(db_path, ttl_seconds=300)
        bandit = ContextualBanditRouter(db_path)
        await telemetry.initialize()
        await cache.initialize()
        await bandit.initialize()

        local_client = _make_mock_client("local") if use_mock else None
        frontier_client = _make_mock_client("frontier") if use_mock else None

        local_provider = LocalProvider(cfg, client=local_client)
        frontier_provider = FrontierProvider(cfg, client=frontier_client)

        app = create_app(
            settings=cfg,
            local_provider=local_provider,
            frontier_provider=frontier_provider,
            telemetry_logger=telemetry,
            response_cache=cache,
            bandit_router=bandit,
        )

        mode_label = "MOCK SIMULATION" if use_mock else f"LIVE ({cfg.local_default_model} + {cfg.frontier_default_model})"
        print(f"\n=== RouteGate Cost-Savings Benchmark [{mode_label}] ===")
        print(f"Baseline comparison model: {baseline_model}\n")
        print(
            f"{'#':>2}  {'Prompt':<24} {'Route':<11} {'Status':>6} {'Tokens':>9} "
            f"{'Latency':>9} {'Actual $':>10} {'Baseline $':>11} {'Saved $':>10}"
        )
        print("-" * 102)

        total_actual = 0.0
        total_baseline = 0.0
        local_count = 0
        frontier_count = 0
        cache_hits = 0
        errors = 0

        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://benchmark",
            ) as client:
                for idx, item in enumerate(WORKLOAD, start=1):
                    resp = await client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "auto",
                            "temperature": item["temp"],
                            "messages": [{"role": "user", "content": item["prompt"]}],
                        },
                    )
                    rows = await telemetry.fetch_recent(limit=1)
                    row = rows[0]

                    is_hit = bool(row["cache_hit"])
                    tier = str(row["tier"])
                    route_label = "CACHE HIT" if is_hit else tier
                    if resp.status_code >= 400:
                        errors += 1
                    elif is_hit:
                        cache_hits += 1
                    elif tier == "local":
                        local_count += 1
                    else:
                        frontier_count += 1

                    p_tok = int(row["prompt_tokens"])
                    c_tok = int(row["completion_tokens"])
                    actual_cost = float(row["estimated_cost_usd"])
                    baseline_cost = estimate_cost_usd(
                        model=baseline_model,
                        tier=Tier.FRONTIER,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        default_input_per_1m=cfg.frontier_default_input_cost_per_1m,
                        default_output_per_1m=cfg.frontier_default_output_cost_per_1m,
                    )
                    saved = max(0.0, baseline_cost - actual_cost)
                    total_actual += actual_cost
                    total_baseline += baseline_cost

                    print(
                        f"{idx:>2}  {item['label']:<24} {route_label:<11} {resp.status_code:>6} "
                        f"{p_tok + c_tok:>9} {float(row['total_latency_ms']):>7.1f}ms "
                        f"${actual_cost:>9.6f} ${baseline_cost:>10.6f} ${saved:>9.6f}"
                    )
        finally:
            await local_provider.aclose()
            await frontier_provider.aclose()
            if local_client is not None:
                await local_client.aclose()
            if frontier_client is not None:
                await frontier_client.aclose()
            await bandit.close()
            await cache.close()
            await telemetry.close()

        total_saved = max(0.0, total_baseline - total_actual)
        pct_saved = (total_saved / total_baseline * 100.0) if total_baseline > 0 else 0.0
        n = len(WORKLOAD)

        print("-" * 102)
        print(f"Total requests:          {n} (local={local_count}, frontier={frontier_count}, cache_hits={cache_hits}, errors={errors})")
        print(f"Always-Frontier cost:    ${total_baseline:.6f} ({baseline_model})")
        print(f"Actual RouteGate cost:   ${total_actual:.6f}")
        print(f"Total USD saved:         ${total_saved:.6f} ({pct_saved:.1f}% savings)")
        if n > 0 and total_baseline > 0:
            per_10k_saved = (total_saved / n) * 10_000
            per_100k_saved = (total_saved / n) * 100_000
            print(f"Projected savings:       ${per_10k_saved:.2f} / 10k reqs  |  ${per_100k_saved:.2f} / 100k reqs\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark RouteGate cost savings.")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run offline simulation with mock providers instead of live Ollama/API calls.",
    )
    parser.add_argument(
        "--compare-model",
        type=str,
        default=None,
        help="Baseline frontier model to compare savings against (e.g. gpt-4o, gemini-2.5-flash).",
    )
    args = parser.parse_args()
    asyncio.run(run_benchmark(use_mock=args.mock, compare_model=args.compare_model))


if __name__ == "__main__":
    main()
