"""Token-based USD cost estimation for RouteGate."""

from dataclasses import dataclass

from routegate.schemas import Tier


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """USD price per 1 million prompt/completion tokens."""

    input_per_1m: float
    output_per_1m: float


# Reference frontier pricing (USD per 1M tokens). Longer prefixes match first.
FRONTIER_MODEL_PRICING: dict[str, ModelPricing] = {
    "gpt-4o-mini": ModelPricing(input_per_1m=0.15, output_per_1m=0.60),
    "gpt-4o": ModelPricing(input_per_1m=2.50, output_per_1m=10.00),
    "gpt-4.1-nano": ModelPricing(input_per_1m=0.10, output_per_1m=0.40),
    "gpt-4.1-mini": ModelPricing(input_per_1m=0.40, output_per_1m=1.60),
    "gpt-4.1": ModelPricing(input_per_1m=2.00, output_per_1m=8.00),
    "o3-mini": ModelPricing(input_per_1m=1.10, output_per_1m=4.40),
    "claude-3-5-haiku": ModelPricing(input_per_1m=0.80, output_per_1m=4.00),
    "claude-3-5-sonnet": ModelPricing(input_per_1m=3.00, output_per_1m=15.00),
}


def _resolve_frontier_pricing(
    model: str,
    default_input_per_1m: float,
    default_output_per_1m: float,
) -> ModelPricing:
    normalized = model.strip().lower()
    if normalized in FRONTIER_MODEL_PRICING:
        return FRONTIER_MODEL_PRICING[normalized]

    # Longest prefix match (e.g. "gpt-4o-mini-2024-07-18" -> "gpt-4o-mini")
    for prefix in sorted(FRONTIER_MODEL_PRICING, key=len, reverse=True):
        if normalized.startswith(prefix):
            return FRONTIER_MODEL_PRICING[prefix]

    return ModelPricing(
        input_per_1m=default_input_per_1m,
        output_per_1m=default_output_per_1m,
    )


def estimate_cost_usd(
    model: str,
    tier: Tier,
    prompt_tokens: int,
    completion_tokens: int,
    *,
    default_input_per_1m: float = 0.15,
    default_output_per_1m: float = 0.60,
) -> float:
    """Estimate request cost in USD. Local tier always costs 0.0."""
    if tier == Tier.LOCAL:
        return 0.0

    safe_prompt = max(0, prompt_tokens)
    safe_completion = max(0, completion_tokens)
    pricing = _resolve_frontier_pricing(
        model=model,
        default_input_per_1m=default_input_per_1m,
        default_output_per_1m=default_output_per_1m,
    )
    cost = (
        safe_prompt * pricing.input_per_1m
        + safe_completion * pricing.output_per_1m
    ) / 1_000_000.0
    return round(cost, 8)
