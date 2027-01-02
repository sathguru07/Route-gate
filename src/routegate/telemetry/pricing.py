"""Token-based USD cost and savings estimation for RouteGate."""

from dataclasses import dataclass
from urllib.parse import urlparse

from routegate.schemas import Tier

_LOCAL_HOSTS: frozenset[str] = frozenset(
    {"localhost", "127.0.0.1", "::1", "0.0.0.0", "host.docker.internal"}
)


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """USD price per 1 million prompt/completion tokens."""

    input_per_1m: float
    output_per_1m: float


# Reference cloud model pricing (USD per 1M tokens). Longer prefixes match first.
FRONTIER_MODEL_PRICING: dict[str, ModelPricing] = {
    "gpt-4o-mini": ModelPricing(input_per_1m=0.15, output_per_1m=0.60),
    "gpt-4o": ModelPricing(input_per_1m=2.50, output_per_1m=10.00),
    "gpt-4.1-nano": ModelPricing(input_per_1m=0.10, output_per_1m=0.40),
    "gpt-4.1-mini": ModelPricing(input_per_1m=0.40, output_per_1m=1.60),
    "gpt-4.1": ModelPricing(input_per_1m=2.00, output_per_1m=8.00),
    "o3-mini": ModelPricing(input_per_1m=1.10, output_per_1m=4.40),
    "claude-3-5-haiku": ModelPricing(input_per_1m=0.80, output_per_1m=4.00),
    "claude-3-5-sonnet": ModelPricing(input_per_1m=3.00, output_per_1m=15.00),
    "gemini-2.5-flash": ModelPricing(input_per_1m=0.15, output_per_1m=0.60),
    "gemini-2.5-pro": ModelPricing(input_per_1m=1.25, output_per_1m=10.00),
    "gemini-2.0-flash": ModelPricing(input_per_1m=0.10, output_per_1m=0.40),
}


def is_local_url(base_url: str) -> bool:
    """Return True if base_url points to a local/self-hosted host (e.g. Ollama)."""
    parsed = urlparse(base_url.strip())
    host = (parsed.hostname or "").lower()
    if not host:
        return False
    return (
        host in _LOCAL_HOSTS
        or host.endswith(".local")
        or host.endswith(".localhost")
        or host.endswith(".test")
    )


def _resolve_model_pricing(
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
    is_local_endpoint: bool | None = None,
) -> float:
    """Estimate request cost in USD.

    Local/self-hosted endpoints (e.g. Ollama on localhost) always cost 0.0.
    Cloud Tier-1 endpoints (e.g. gpt-4o-mini in single-API-key mode) are billed
    using their actual model rates when ``is_local_endpoint=False``.
    """
    treat_as_free_local = (
        is_local_endpoint if is_local_endpoint is not None else (tier == Tier.LOCAL)
    )
    if treat_as_free_local:
        return 0.0

    safe_prompt = max(0, prompt_tokens)
    safe_completion = max(0, completion_tokens)
    pricing = _resolve_model_pricing(
        model=model,
        default_input_per_1m=default_input_per_1m,
        default_output_per_1m=default_output_per_1m,
    )
    cost = (
        safe_prompt * pricing.input_per_1m
        + safe_completion * pricing.output_per_1m
    ) / 1_000_000.0
    return round(cost, 8)


def estimate_savings_usd(
    *,
    baseline_model: str,
    prompt_tokens: int,
    completion_tokens: int,
    actual_cost_usd: float,
    default_input_per_1m: float = 0.15,
    default_output_per_1m: float = 0.60,
) -> float:
    """Estimate USD saved compared with sending the request to the baseline frontier model."""
    baseline_cost = estimate_cost_usd(
        model=baseline_model,
        tier=Tier.FRONTIER,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        default_input_per_1m=default_input_per_1m,
        default_output_per_1m=default_output_per_1m,
        is_local_endpoint=False,
    )
    return round(max(0.0, baseline_cost - actual_cost_usd), 8)
