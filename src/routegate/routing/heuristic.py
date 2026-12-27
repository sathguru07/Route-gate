"""Rule- and heuristic-based automatic router (local vs. frontier)."""

import re
from typing import Any

from pydantic import BaseModel, Field

from routegate.schemas import ChatCompletionRequest, ChatMessage, Tier

_REASONING_KEYWORDS: tuple[str, ...] = (
    "architect",
    "architecture",
    "algorithm",
    "benchmark",
    "compare and contrast",
    "complexity",
    "debug",
    "distributed",
    "explain why",
    "mathematical",
    "optimize",
    "proof",
    "prove",
    "refactor",
    "root cause",
    "security audit",
    "sql query",
    "step by step",
    "system design",
    "theorem",
    "trade-off",
    "tradeoff",
    "vulnerability",
)

_CODE_PATTERN = re.compile(
    r"```|def\s+\w+\(|class\s+\w+|function\s+\w+\(|SELECT\s+.+\s+FROM\s+|import\s+\w+",
    re.IGNORECASE,
)


class RoutingDecision(BaseModel):
    """Structured explanation of why RouteGate selected a tier."""

    tier: Tier
    score: float = Field(ge=0.0, le=1.0)
    reason: str
    signals: list[str] = Field(default_factory=list)


def _extract_text_and_multimodal(
    messages: list[ChatMessage],
) -> tuple[str, bool]:
    """Flatten text across all messages and detect multimodal image inputs."""
    text_parts: list[str] = []
    has_multimodal = False

    for msg in messages:
        content = msg.content
        if isinstance(content, str):
            text_parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                part_type = str(part.get("type") or "").lower()
                if part_type in {"image_url", "input_image", "image"}:
                    has_multimodal = True
                elif isinstance(part.get("text"), str):
                    text_parts.append(part["text"])

    return "\n".join(text_parts), has_multimodal


class HeuristicRouter:
    """Scores prompt complexity (0.0-1.0) to automatically pick local vs. frontier."""

    def __init__(self, *, frontier_threshold: float = 0.5) -> None:
        self._threshold = frontier_threshold

    @property
    def frontier_threshold(self) -> float:
        """Score >= threshold routes to frontier; lower scores route to local."""
        return self._threshold

    def decide(self, request: ChatCompletionRequest) -> RoutingDecision:
        """Analyze a ChatCompletionRequest and return a RoutingDecision."""
        raw_score = 0.0
        signals: list[str] = []
        extra: dict[str, Any] = request.model_extra or {}

        # 1. Tool / function calling
        if extra.get("tools") or extra.get("functions"):
            raw_score += 0.45
            signals.append("tools_requested")

        # 2. Structured JSON schema output
        response_format = extra.get("response_format")
        if isinstance(response_format, dict) and response_format.get("type") in {
            "json_schema",
            "json_object",
        }:
            raw_score += 0.30
            signals.append("structured_output")

        # 3. Extract text & multimodal check
        combined_text, has_multimodal = _extract_text_and_multimodal(
            request.messages
        )
        if has_multimodal:
            raw_score += 0.50
            signals.append("multimodal_input")

        # 4. Prompt length
        char_count = len(combined_text)
        if char_count >= 1500:
            raw_score += 0.35
            signals.append("long_prompt")
        elif char_count >= 600:
            raw_score += 0.20
            signals.append("medium_prompt")

        # 5. Multi-turn conversation depth
        if len(request.messages) >= 6:
            raw_score += 0.20
            signals.append("deep_conversation")

        # 6. Code / technical syntax
        if _CODE_PATTERN.search(combined_text):
            raw_score += 0.30
            signals.append("code_detected")

        # 7. Complex reasoning keywords
        lowered = combined_text.lower()
        if any(keyword in lowered for keyword in _REASONING_KEYWORDS):
            raw_score += 0.30
            signals.append("reasoning_keywords")

        # 8. High max_tokens budget
        if request.max_tokens is not None and request.max_tokens >= 1500:
            raw_score += 0.20
            signals.append("high_max_tokens")

        score = min(1.0, round(raw_score, 3))
        if score >= self._threshold:
            signal_summary = ", ".join(signals) if signals else "threshold"
            return RoutingDecision(
                tier=Tier.FRONTIER,
                score=score,
                reason=f"auto:frontier ({signal_summary})",
                signals=signals,
            )

        signal_summary = ", ".join(signals) if signals else "simple_prompt"
        return RoutingDecision(
            tier=Tier.LOCAL,
            score=score,
            reason=f"auto:local ({signal_summary})",
            signals=signals,
        )
