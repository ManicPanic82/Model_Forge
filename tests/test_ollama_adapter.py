from __future__ import annotations

import threading

import pytest

from model_forge.tools import OllamaGenerationAdapter


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeClient:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return FakeResponse(self.payload)


def test_ollama_adapter_returns_normalized_tool_call_and_sends_schemas():
    call = {
        "id": "call-1",
        "type": "function",
        "function": {"name": "lookup.value", "arguments": {"key": "x"}},
    }
    client = FakeClient({
        "message": {"role": "assistant", "content": None, "tool_calls": [call]}
    })
    adapter = OllamaGenerationAdapter(
        "http://127.0.0.1:11434/",
        "local-model",
        options={"temperature": 0.1, "num_predict": 128},
        client=client,
    )
    tools = [{"type": "function", "function": {"name": "lookup.value", "parameters": {"type": "object"}}}]
    result = adapter.generate([{"role": "user", "content": "lookup"}], tools)

    assert result == {"role": "assistant", "content": None, "tool_calls": [call]}
    url, request = client.calls[0]
    assert url == "http://127.0.0.1:11434/api/chat"
    assert request["json"]["model"] == "local-model"
    assert request["json"]["tools"] == tools
    assert request["json"]["stream"] is False


def test_ollama_adapter_returns_normalized_text_message():
    adapter = OllamaGenerationAdapter(
        "http://localhost:11434",
        "local-model",
        client=FakeClient({"message": {"role": "assistant", "content": "Hello."}}),
    )
    assert adapter.generate([], []) == {"role": "assistant", "content": "Hello."}


def test_ollama_adapter_rejects_unsafe_endpoint_and_invalid_timeout():
    with pytest.raises(ValueError, match="absolute HTTP"):
        OllamaGenerationAdapter("file:///tmp", "model", client=FakeClient({}))
    with pytest.raises(ValueError, match="timeout"):
        OllamaGenerationAdapter("http://localhost:11434", "model", timeout_seconds=0.1, client=FakeClient({}))


def test_ollama_adapter_observes_cancellation_before_request():
    client = FakeClient({"message": {"role": "assistant", "content": "Never sent"}})
    adapter = OllamaGenerationAdapter("http://localhost:11434", "model", client=client)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(InterruptedError):
        adapter.generate([], [], cancel)
    assert client.calls == []


def test_ollama_adapter_rejects_malformed_server_responses():
    adapter = OllamaGenerationAdapter(
        "http://localhost:11434",
        "model",
        client=FakeClient({"message": {"role": "user", "content": "wrong"}}),
    )
    with pytest.raises(RuntimeError, match="non-assistant"):
        adapter.generate([], [])
