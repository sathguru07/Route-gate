"""SQLite-backed exact-match response cache with TTL expiration."""

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiosqlite

from routegate.schemas import ChatCompletionRequest, Tier

CREATE_CACHE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS response_cache (
    cache_key TEXT PRIMARY KEY,
    response_json TEXT NOT NULL,
    model TEXT NOT NULL,
    tier TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
"""

UPSERT_CACHE_SQL = """
INSERT INTO response_cache (
    cache_key,
    response_json,
    model,
    tier,
    prompt_tokens,
    completion_tokens,
    created_at,
    expires_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(cache_key) DO UPDATE SET
    response_json = excluded.response_json,
    model = excluded.model,
    tier = excluded.tier,
    prompt_tokens = excluded.prompt_tokens,
    completion_tokens = excluded.completion_tokens,
    created_at = excluded.created_at,
    expires_at = excluded.expires_at;
"""


@dataclass(slots=True)
class CachedResponse:
    """Deserialized cache entry."""

    payload: dict[str, Any]
    model: str
    tier: Tier
    prompt_tokens: int
    completion_tokens: int


def build_cache_key(
    *,
    tier: Tier,
    resolved_model: str,
    request: ChatCompletionRequest,
) -> str:
    """Build a deterministic SHA-256 cache key for a chat completion request."""
    normalized = request.model_dump(exclude_none=True)
    normalized["model"] = resolved_model
    normalized["stream"] = False
    canonical = json.dumps(
        {"tier": tier.value, "request": normalized},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ResponseCache:
    """Async SQLite cache storing non-streaming deterministic completions."""

    def __init__(
        self,
        db_path: str | Path = "routegate.db",
        *,
        ttl_seconds: int = 300,
    ) -> None:
        self._db_path = str(db_path)
        self._ttl_seconds = ttl_seconds
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        """Open SQLite connection and ensure the response_cache table exists."""
        if self._conn is not None:
            return

        if self._db_path != ":memory:":
            parent = Path(self._db_path).parent
            if str(parent) not in ("", "."):
                parent.mkdir(parents=True, exist_ok=True)

        self._conn = await aiosqlite.connect(self._db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute(CREATE_CACHE_TABLE_SQL)
        await self._conn.commit()

    async def get(self, cache_key: str) -> CachedResponse | None:
        """Return a non-expired CachedResponse for cache_key, or None."""
        now = time.time()
        async with self._lock:
            if self._conn is None:
                await self.initialize()
            assert self._conn is not None

            async with self._conn.execute(
                """
                SELECT response_json, model, tier, prompt_tokens, completion_tokens, expires_at
                FROM response_cache
                WHERE cache_key = ?
                """,
                (cache_key,),
            ) as cursor:
                row = await cursor.fetchone()

            if row is None:
                return None

            if float(row["expires_at"]) <= now:
                await self._conn.execute(
                    "DELETE FROM response_cache WHERE cache_key = ?",
                    (cache_key,),
                )
                await self._conn.commit()
                return None

            return CachedResponse(
                payload=json.loads(row["response_json"]),
                model=str(row["model"]),
                tier=Tier(row["tier"]),
                prompt_tokens=int(row["prompt_tokens"]),
                completion_tokens=int(row["completion_tokens"]),
            )

    async def set(
        self,
        *,
        cache_key: str,
        payload: dict[str, Any],
        model: str,
        tier: Tier,
        prompt_tokens: int,
        completion_tokens: int,
        ttl_seconds: int | None = None,
    ) -> None:
        """Store or overwrite a cached completion payload."""
        effective_ttl = (
            self._ttl_seconds if ttl_seconds is None else ttl_seconds
        )
        if effective_ttl <= 0:
            return

        now = time.time()
        expires_at = now + effective_ttl
        encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)

        async with self._lock:
            if self._conn is None:
                await self.initialize()
            assert self._conn is not None

            await self._conn.execute(
                UPSERT_CACHE_SQL,
                (
                    cache_key,
                    encoded,
                    model,
                    tier.value,
                    prompt_tokens,
                    completion_tokens,
                    now,
                    expires_at,
                ),
            )
            await self._conn.commit()

    async def close(self) -> None:
        """Close the underlying SQLite connection."""
        async with self._lock:
            if self._conn is not None:
                await self._conn.close()
                self._conn = None
