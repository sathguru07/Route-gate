"""Unit tests for LocalProvider and FrontierProvider using httpx.MockTransport."""

import json

import httpx

from routegate.config import Settings
from routegate.providers import FrontierProvider, LocalProvider
from routegate.schemas import ChatCompletionRequest, ChatMessage
from .conftest import make_completion_payload, make_sse_body


async def test_local_provider_json_completion_uses_default_model(
    test_settings: Settings,
) -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        body = json.loads(request.content.decode("utf-8"))
        captured["body"] = body
        return httpx.Response(
            200,
            json=make_completion_payload(model=body["model"], content="Hi local"),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = LocalProvider(test_settings, client=client)
        req = ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="Hello")]
        )
        result = await provider.chat_completion(req)

    assert captured["url"] == "http://local-mock.test/v1/chat/completions"
    assert captured["auth"] is None
    assert result.status_code == 200
    assert result.model == "llama3.2"
    assert result.prompt_tokens == 12
    assert result.completion_tokens == 8
    assert result.total_latency_ms >= 0.0
    assert result.ttft_ms == result.total_latency_ms


async def test_frontier_provider_sends_bearer_token_and_stream_usage(
    test_settings: Settings,
) -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        body = json.loads(request.content.decode("utf-8"))
        captured["body"] = body
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=make_sse_body(
                model=body["model"],
                tokens=["Hi", " frontier"],
                prompt_tokens=20,
                completion_tokens=7,
            ),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = FrontierProvider(test_settings, client=client)
        req = ChatCompletionRequest(
            model="gpt-4o-mini",
            messages=[ChatMessage(role="user", content="Stream please")],
            stream=True,
        )
        opened = await provider.stream_chat_completion(req)
        assert opened.status_code == 200
        assert opened.stream is not None
        chunks = [chunk async for chunk in opened.stream]

    assert captured["url"] == "https://frontier-mock.test/v1/chat/completions"
    assert captured["auth"] == "Bearer sk-test-frontier-key"
    assert captured["body"]["stream"] is True  # type: ignore[index]
    assert captured["body"]["stream_options"] == {"include_usage": True}  # type: ignore[index]
    assert any("[DONE]" in c for c in chunks)
    assert opened.metrics.model == "gpt-4o-mini"
    assert opened.metrics.prompt_tokens == 20
    assert opened.metrics.completion_tokens == 7
    assert opened.metrics.ttft_ms is not None
    assert opened.metrics.total_latency_ms >= opened.metrics.ttft_ms


async def test_provider_handles_timeout_as_504(test_settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = LocalProvider(test_settings, client=client)
        req = ChatCompletionRequest(
            model="llama3.2",
            messages=[ChatMessage(role="user", content="Hello")],
        )
        result = await provider.chat_completion(req)

    assert result.status_code == 504
    assert "timeout" in result.payload["error"]["message"].lower()
