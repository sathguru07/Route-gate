"""Shared pytest fixtures and OpenAI mock payload helpers."""

import json
from pathlib import Path
from typing import Any

import pytest

from routegate.config import Settings


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Return isolated Settings pointing to a temporary SQLite DB."""
    return Settings(
        local_base_url="http://local-mock.test/v1",
        local_default_model="llama3.2",
        local_api_key="",
        frontier_base_url="https://frontier-mock.test/v1",
        frontier_api_key="sk-test-frontier-key",
        frontier_default_model="gpt-4o-mini",
        upstream_timeout_seconds=10.0,
        routegate_db_path=str(tmp_path / "test_routegate.db"),
        frontier_default_input_cost_per_1m=0.15,
        frontier_default_output_cost_per_1m=0.60,
    )


def make_completion_payload(
    *,
    model: str,
    content: str = "Hello from mock!",
    prompt_tokens: int = 12,
    completion_tokens: int = 8,
) -> dict[str, Any]:
    """Build a valid OpenAI non-streaming chat completion JSON payload."""
    return {
        "id": "chatcmpl-test123",
        "object": "chat.completion",
        "created": 1735000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def make_sse_body(
    *,
    model: str,
    tokens: list[str] | None = None,
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    include_usage: bool = True,
) -> bytes:
    """Build an OpenAI-compatible SSE byte payload."""
    chunks = tokens or ["Hello", " world", "!"]
    lines: list[str] = []

    for idx, piece in enumerate(chunks):
        chunk_obj = {
            "id": "chatcmpl-stream-1",
            "object": "chat.completion.chunk",
            "created": 1735000000,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": piece}
                    if idx == 0
                    else {"content": piece},
                    "finish_reason": None,
                }
            ],
        }
        lines.append(f"data: {json.dumps(chunk_obj)}\n\n")

    final_chunk: dict[str, Any] = {
        "id": "chatcmpl-stream-1",
        "object": "chat.completion.chunk",
        "created": 1735000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": "stop",
            }
        ],
    }
    if include_usage:
        final_chunk["usage"] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
    lines.append(f"data: {json.dumps(final_chunk)}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")
