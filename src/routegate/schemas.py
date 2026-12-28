"""Pydantic v2 schemas matching the OpenAI Chat Completions API."""

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Tier(StrEnum):
    """Supported routing tiers for v0.1."""

    LOCAL = "local"
    FRONTIER = "frontier"


class ChatMessage(BaseModel):
    """A single chat message in an OpenAI chat completion conversation."""

    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible POST /v1/chat/completions request body."""

    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[ChatMessage] = Field(..., min_length=1)
    stream: bool = False
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, gt=0)
    stream_options: dict[str, Any] | None = None


class Usage(BaseModel):
    """Token usage statistics returned by OpenAI-compatible providers."""

    model_config = ConfigDict(extra="allow")

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionChoice(BaseModel):
    """A single completion choice in a non-streaming response."""

    model_config = ConfigDict(extra="allow")

    index: int = 0
    message: ChatMessage
    finish_reason: str | None = None


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible non-streaming chat completion response."""

    model_config = ConfigDict(extra="allow")

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: Usage | None = None


class ChatCompletionChunkDelta(BaseModel):
    """Incremental message delta inside a streaming SSE chunk."""

    model_config = ConfigDict(extra="allow")

    role: str | None = None
    content: str | None = None


class ChatCompletionChunkChoice(BaseModel):
    """A single choice delta inside a streaming SSE chunk."""

    model_config = ConfigDict(extra="allow")

    index: int = 0
    delta: ChatCompletionChunkDelta
    finish_reason: str | None = None


class ChatCompletionChunk(BaseModel):
    """OpenAI-compatible streaming SSE chat completion chunk."""

    model_config = ConfigDict(extra="allow")

    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChatCompletionChunkChoice]
    usage: Usage | None = None


class FeedbackRequest(BaseModel):
    """Quality feedback submitted for a completed RouteGate request."""

    request_id: str = Field(..., min_length=1)
    score: float = Field(..., ge=0.0, le=1.0)
    comment: str | None = None
