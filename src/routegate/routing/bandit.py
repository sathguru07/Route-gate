"""SQLite-persisted UCB1 contextual bandit router over prompt complexity buckets."""

import asyncio
import math
from pathlib import Path
from typing import Literal

import aiosqlite
from pydantic import BaseModel, Field

from routegate.routing.heuristic import HeuristicRouter, RoutingDecision
from routegate.schemas import ChatCompletionRequest, Tier

PromptBucket = Literal["low", "medium", "high"]

CREATE_BANDIT_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS bandit_arms (
    bucket TEXT NOT NULL,
    tier TEXT NOT NULL,
    pulls INTEGER NOT NULL DEFAULT 0,
    reward_sum REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (bucket, tier)
);
"""

UPSERT_BANDIT_ARM_SQL = """
INSERT INTO bandit_arms (bucket, tier, pulls, reward_sum)
VALUES (?, ?, 1, ?)
ON CONFLICT(bucket, tier) DO UPDATE SET
    pulls = bandit_arms.pulls + 1,
    reward_sum = bandit_arms.reward_sum + excluded.reward_sum;
"""


def score_to_bucket(score: float) -> PromptBucket:
    """Map a continuous heuristic complexity score (0.0-1.0) into a discrete bucket."""
    if score < 0.30:
        return "low"
    if score < 0.65:
        return "medium"
    return "high"


class BanditArmStats(BaseModel):
    """Learned statistics for a single (prompt_bucket, tier) arm."""

    bucket: PromptBucket
    tier: Tier
    pulls: int = Field(default=0, ge=0)
    reward_sum: float = Field(default=0.0, ge=0.0)
    mean_reward: float = Field(default=0.0, ge=0.0)


class ContextualBanditRouter:
    """UCB1 contextual bandit balancing user quality feedback against frontier cost."""

    def __init__(
        self,
        db_path: str | Path = "routegate.db",
        *,
        heuristic_router: HeuristicRouter | None = None,
        exploration_c: float = 1.0,
        cost_penalty: float = 0.15,
    ) -> None:
        self._db_path = str(db_path)
        self._heuristic = heuristic_router or HeuristicRouter()
        self._exploration_c = exploration_c
        self._cost_penalty = cost_penalty
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        """Open SQLite connection and ensure the bandit_arms table exists."""
        if self._conn is not None:
            return

        if self._db_path != ":memory:":
            parent = Path(self._db_path).parent
            if str(parent) not in ("", "."):
                parent.mkdir(parents=True, exist_ok=True)

        self._conn = await aiosqlite.connect(self._db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute(CREATE_BANDIT_TABLE_SQL)
        await self._conn.commit()

    async def _fetch_bucket_arms(
        self, bucket: PromptBucket
    ) -> dict[Tier, BanditArmStats]:
        assert self._conn is not None
        arms: dict[Tier, BanditArmStats] = {
            Tier.LOCAL: BanditArmStats(bucket=bucket, tier=Tier.LOCAL),
            Tier.FRONTIER: BanditArmStats(bucket=bucket, tier=Tier.FRONTIER),
        }
        async with self._conn.execute(
            "SELECT bucket, tier, pulls, reward_sum FROM bandit_arms WHERE bucket = ?",
            (bucket,),
        ) as cursor:
            rows = await cursor.fetchall()

        for row in rows:
            tier = Tier(row["tier"])
            pulls = int(row["pulls"])
            reward_sum = float(row["reward_sum"])
            arms[tier] = BanditArmStats(
                bucket=bucket,
                tier=tier,
                pulls=pulls,
                reward_sum=round(reward_sum, 6),
                mean_reward=round(reward_sum / pulls, 6) if pulls > 0 else 0.0,
            )
        return arms

    async def decide(self, request: ChatCompletionRequest) -> RoutingDecision:
        """Choose local vs. frontier for the prompt's complexity bucket via UCB1."""
        heuristic_decision = self._heuristic.decide(request)
        bucket = score_to_bucket(heuristic_decision.score)

        async with self._lock:
            if self._conn is None:
                await self.initialize()
            arms = await self._fetch_bucket_arms(bucket)

        local_arm = arms[Tier.LOCAL]
        frontier_arm = arms[Tier.FRONTIER]

        # Cold-start: ensure both arms get explored at least once per bucket,
        # starting with the heuristic's preferred tier.
        if local_arm.pulls == 0 and frontier_arm.pulls == 0:
            chosen = heuristic_decision.tier
            reason = f"bandit:{chosen.value} (bucket={bucket}, cold_start)"
        elif local_arm.pulls == 0:
            chosen = Tier.LOCAL
            reason = f"bandit:local (bucket={bucket}, explore_unseen)"
        elif frontier_arm.pulls == 0:
            chosen = Tier.FRONTIER
            reason = f"bandit:frontier (bucket={bucket}, explore_unseen)"
        else:
            total_pulls = local_arm.pulls + frontier_arm.pulls
            ln_total = math.log(total_pulls)
            local_ucb = local_arm.mean_reward + self._exploration_c * math.sqrt(
                ln_total / local_arm.pulls
            )
            frontier_ucb = (
                frontier_arm.mean_reward
                + self._exploration_c * math.sqrt(ln_total / frontier_arm.pulls)
            )
            if frontier_ucb > local_ucb:
                chosen = Tier.FRONTIER
                reason = (
                    f"bandit:frontier (bucket={bucket}, ucb={frontier_ucb:.3f} vs {local_ucb:.3f})"
                )
            else:
                chosen = Tier.LOCAL
                reason = (
                    f"bandit:local (bucket={bucket}, ucb={local_ucb:.3f} vs {frontier_ucb:.3f})"
                )

        return RoutingDecision(
            tier=chosen,
            score=heuristic_decision.score,
            reason=reason,
            signals=[f"bucket:{bucket}", *heuristic_decision.signals],
        )

    async def update(
        self,
        *,
        bucket: PromptBucket,
        tier: Tier,
        quality_score: float,
    ) -> BanditArmStats:
        """Update arm statistics with a user feedback score (0.0-1.0)."""
        penalty = self._cost_penalty if tier == Tier.FRONTIER else 0.0
        effective_reward = max(0.0, min(1.0, quality_score - penalty))

        async with self._lock:
            if self._conn is None:
                await self.initialize()
            assert self._conn is not None

            await self._conn.execute(
                UPSERT_BANDIT_ARM_SQL,
                (bucket, tier.value, effective_reward),
            )
            await self._conn.commit()
            arms = await self._fetch_bucket_arms(bucket)
            return arms[tier]

    async def get_all_arms(self) -> list[BanditArmStats]:
        """Return stats for all (bucket, tier) arms."""
        async with self._lock:
            if self._conn is None:
                await self.initialize()
            assert self._conn is not None

            result: list[BanditArmStats] = []
            for bucket in ("low", "medium", "high"):
                arms = await self._fetch_bucket_arms(bucket)
                result.append(arms[Tier.LOCAL])
                result.append(arms[Tier.FRONTIER])
            return result

    async def close(self) -> None:
        """Close the underlying SQLite connection."""
        async with self._lock:
            if self._conn is not None:
                await self._conn.close()
                self._conn = None
