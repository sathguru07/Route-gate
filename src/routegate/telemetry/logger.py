"""Async SQLite telemetry logger and aggregate stats for RouteGate."""

import asyncio
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite
from pydantic import BaseModel, Field

from routegate.schemas import Tier

CREATE_REQUESTS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    model TEXT NOT NULL,
    tier TEXT NOT NULL,
    ttft_ms REAL,
    total_latency_ms REAL NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    estimated_cost_usd REAL NOT NULL,
    status_code INTEGER NOT NULL,
    cache_hit INTEGER NOT NULL DEFAULT 0,
    fallback_used INTEGER NOT NULL DEFAULT 0,
    route_reason TEXT NOT NULL DEFAULT 'explicit',
    request_id TEXT NOT NULL DEFAULT '',
    prompt_bucket TEXT NOT NULL DEFAULT 'low',
    feedback_score REAL,
    estimated_savings_usd REAL NOT NULL DEFAULT 0.0,
    saved_frontier_tokens INTEGER NOT NULL DEFAULT 0
);
"""

INSERT_REQUEST_SQL = """
INSERT INTO requests (
    timestamp,
    model,
    tier,
    ttft_ms,
    total_latency_ms,
    prompt_tokens,
    completion_tokens,
    estimated_cost_usd,
    status_code,
    cache_hit,
    fallback_used,
    route_reason,
    request_id,
    prompt_bucket,
    feedback_score,
    estimated_savings_usd,
    saved_frontier_tokens
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
"""

STATS_QUERY_SQL = """
SELECT
    COUNT(*) AS total_requests,
    COALESCE(SUM(CASE WHEN tier = 'local' THEN 1 ELSE 0 END), 0) AS local_requests,
    COALESCE(SUM(CASE WHEN tier = 'frontier' THEN 1 ELSE 0 END), 0) AS frontier_requests,
    COALESCE(SUM(CASE WHEN cache_hit = 1 THEN 1 ELSE 0 END), 0) AS cache_hits,
    COALESCE(SUM(CASE WHEN fallback_used = 1 THEN 1 ELSE 0 END), 0) AS fallback_count,
    COALESCE(SUM(CASE WHEN status_code >= 400 THEN 1 ELSE 0 END), 0) AS error_requests,
    AVG(ttft_ms) AS avg_ttft_ms,
    AVG(total_latency_ms) AS avg_latency_ms,
    COALESCE(SUM(prompt_tokens), 0) AS total_prompt_tokens,
    COALESCE(SUM(completion_tokens), 0) AS total_completion_tokens,
    COALESCE(SUM(estimated_cost_usd), 0.0) AS total_cost_usd,
    COALESCE(SUM(estimated_savings_usd), 0.0) AS total_savings_usd,
    COALESCE(SUM(saved_frontier_tokens), 0) AS total_saved_frontier_tokens
FROM requests;
"""


class TelemetryRecord(BaseModel):
    """Structured telemetry record persisted for every proxied request."""

    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    model: str
    tier: Tier
    ttft_ms: float | None = None
    total_latency_ms: float = Field(ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    status_code: int
    cache_hit: bool = False
    fallback_used: bool = False
    route_reason: str = "explicit"
    request_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    prompt_bucket: str = "low"
    feedback_score: float | None = Field(default=None, ge=0.0, le=1.0)
    estimated_savings_usd: float = Field(default=0.0, ge=0.0)
    saved_frontier_tokens: int = Field(default=0, ge=0)


class TelemetryStats(BaseModel):
    """Aggregate summary metrics returned by GET /v1/stats."""

    total_requests: int = 0
    local_requests: int = 0
    frontier_requests: int = 0
    cache_hits: int = 0
    fallback_count: int = 0
    error_requests: int = 0
    avg_ttft_ms: float | None = None
    avg_latency_ms: float | None = None
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cost_usd: float = 0.0
    total_savings_usd: float = 0.0
    total_saved_frontier_tokens: int = 0
    savings_pct: float = 0.0


class TelemetryLogger:
    """Writes request telemetry rows to a local SQLite database."""

    def __init__(self, db_path: str | Path = "routegate.db") -> None:
        self._db_path = str(db_path)
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    @property
    def db_path(self) -> str:
        """Configured SQLite database path."""
        return self._db_path

    async def initialize(self) -> None:
        """Open the SQLite connection, create table, and apply v0.2 migrations."""
        if self._conn is not None:
            return

        if self._db_path != ":memory:":
            parent = Path(self._db_path).parent
            if str(parent) not in ("", "."):
                parent.mkdir(parents=True, exist_ok=True)

        self._conn = await aiosqlite.connect(self._db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute(CREATE_REQUESTS_TABLE_SQL)
        await self._migrate_schema()
        await self._conn.commit()

    async def _migrate_schema(self) -> None:
        """Safely add v0.2 columns to pre-existing v0.1 SQLite databases."""
        assert self._conn is not None
        async with self._conn.execute("PRAGMA table_info(requests);") as cursor:
            columns = {row["name"] for row in await cursor.fetchall()}

        if "cache_hit" not in columns:
            await self._conn.execute(
                "ALTER TABLE requests ADD COLUMN cache_hit INTEGER NOT NULL DEFAULT 0;"
            )
        if "fallback_used" not in columns:
            await self._conn.execute(
                "ALTER TABLE requests ADD COLUMN fallback_used INTEGER NOT NULL DEFAULT 0;"
            )
        if "route_reason" not in columns:
            await self._conn.execute(
                "ALTER TABLE requests ADD COLUMN route_reason TEXT NOT NULL DEFAULT 'explicit';"
            )
        if "request_id" not in columns:
            await self._conn.execute(
                "ALTER TABLE requests ADD COLUMN request_id TEXT NOT NULL DEFAULT '';"
            )
        if "prompt_bucket" not in columns:
            await self._conn.execute(
                "ALTER TABLE requests ADD COLUMN prompt_bucket TEXT NOT NULL DEFAULT 'low';"
            )
        if "feedback_score" not in columns:
            await self._conn.execute(
                "ALTER TABLE requests ADD COLUMN feedback_score REAL;"
            )
        if "estimated_savings_usd" not in columns:
            await self._conn.execute(
                "ALTER TABLE requests ADD COLUMN estimated_savings_usd REAL NOT NULL DEFAULT 0.0;"
            )
        if "saved_frontier_tokens" not in columns:
            await self._conn.execute(
                "ALTER TABLE requests ADD COLUMN saved_frontier_tokens INTEGER NOT NULL DEFAULT 0;"
            )

    async def log(self, record: TelemetryRecord) -> None:
        """Insert a single TelemetryRecord into SQLite."""
        async with self._lock:
            if self._conn is None:
                await self.initialize()
            assert self._conn is not None

            await self._conn.execute(
                INSERT_REQUEST_SQL,
                (
                    record.timestamp,
                    record.model,
                    record.tier.value,
                    record.ttft_ms,
                    record.total_latency_ms,
                    record.prompt_tokens,
                    record.completion_tokens,
                    record.estimated_cost_usd,
                    record.status_code,
                    int(record.cache_hit),
                    int(record.fallback_used),
                    record.route_reason,
                    record.request_id,
                    record.prompt_bucket,
                    record.feedback_score,
                    record.estimated_savings_usd,
                    record.saved_frontier_tokens,
                ),
            )
            await self._conn.commit()

    async def fetch_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return the most recent telemetry rows (newest first)."""
        async with self._lock:
            if self._conn is None:
                await self.initialize()
            assert self._conn is not None

            async with self._conn.execute(
                "SELECT * FROM requests ORDER BY id DESC LIMIT ?",
                (limit,),
            ) as cursor:
                rows = await cursor.fetchall()
                return [dict(row) for row in rows]

    async def record_feedback(
        self, request_id: str, score: float
    ) -> dict[str, Any] | None:
        """Attach a feedback_score (0.0-1.0) to an existing request_id and return the row."""
        async with self._lock:
            if self._conn is None:
                await self.initialize()
            assert self._conn is not None

            async with self._conn.execute(
                "SELECT * FROM requests WHERE request_id = ? ORDER BY id DESC LIMIT 1",
                (request_id,),
            ) as cursor:
                row = await cursor.fetchone()

            if row is None:
                return None

            await self._conn.execute(
                "UPDATE requests SET feedback_score = ? WHERE id = ?",
                (score, row["id"]),
            )
            await self._conn.commit()

            updated = dict(row)
            updated["feedback_score"] = score
            return updated

    async def get_stats(self) -> TelemetryStats:
        """Return aggregate statistics across all logged requests."""
        async with self._lock:
            if self._conn is None:
                await self.initialize()
            assert self._conn is not None

            async with self._conn.execute(STATS_QUERY_SQL) as cursor:
                row = await cursor.fetchone()

            if row is None or int(row["total_requests"]) == 0:
                return TelemetryStats()

            total_cost = round(float(row["total_cost_usd"]), 8)
            total_savings = round(float(row["total_savings_usd"]), 8)
            baseline_total = total_cost + total_savings
            savings_pct = (
                round((total_savings / baseline_total) * 100.0, 2)
                if baseline_total > 0.0
                else 0.0
            )

            return TelemetryStats(
                total_requests=int(row["total_requests"]),
                local_requests=int(row["local_requests"]),
                frontier_requests=int(row["frontier_requests"]),
                cache_hits=int(row["cache_hits"]),
                fallback_count=int(row["fallback_count"]),
                error_requests=int(row["error_requests"]),
                avg_ttft_ms=(
                    round(float(row["avg_ttft_ms"]), 3)
                    if row["avg_ttft_ms"] is not None
                    else None
                ),
                avg_latency_ms=(
                    round(float(row["avg_latency_ms"]), 3)
                    if row["avg_latency_ms"] is not None
                    else None
                ),
                total_prompt_tokens=int(row["total_prompt_tokens"]),
                total_completion_tokens=int(row["total_completion_tokens"]),
                total_cost_usd=total_cost,
                total_savings_usd=total_savings,
                total_saved_frontier_tokens=int(row["total_saved_frontier_tokens"]),
                savings_pct=savings_pct,
            )

    async def close(self) -> None:
        """Close the underlying SQLite connection."""
        async with self._lock:
            if self._conn is not None:
                await self._conn.close()
                self._conn = None
