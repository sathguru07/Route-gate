"""Async SQLite telemetry logger for RouteGate."""

import asyncio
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
    status_code INTEGER NOT NULL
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
    status_code
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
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
        """Open the SQLite connection and ensure the requests table exists."""
        if self._conn is not None:
            return

        if self._db_path != ":memory:":
            parent = Path(self._db_path).parent
            if str(parent) not in ("", "."):
                parent.mkdir(parents=True, exist_ok=True)

        self._conn = await aiosqlite.connect(self._db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute(CREATE_REQUESTS_TABLE_SQL)
        await self._conn.commit()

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

    async def close(self) -> None:
        """Close the underlying SQLite connection."""
        async with self._lock:
            if self._conn is not None:
                await self._conn.close()
                self._conn = None
