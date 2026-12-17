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


def test_ollama_adapter_normalizes_native_tool_calls_without_ids():
    client = FakeClient({
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "function": {
                    "name": "lookup.value",
                    "arguments": {"key": "x"},
                }
            }],
        }
    })
    adapter = OllamaGenerationAdapter("http://localhost:11434", "local", client=client)
    result = adapter.generate([], [])
    call = result["tool_calls"][0]
    assert call["id"].startswith("ollama-")
    assert call["type"] == "function"
    assert call["function"] == {
        "name": "lookup.value",
        "arguments": {"key": "x"},
    }


def test_ollama_adapter_translates_normalized_history_to_native_messages():
    client = FakeClient({"message": {"role": "assistant", "content": "Done."}})
    adapter = OllamaGenerationAdapter("http://localhost:11434", "local", client=client)
    messages = [
        {"role": "user", "content": "Lookup."},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call-1",
            "type": "function",
            "function": {"name": "lookup.value", "arguments": {"key": "x"}},
        }]},
        {
            "role": "tool",
            "tool_call_id": "call-1",
            "name": "lookup.value",
            "content": "Found.",
        },
    ]
    adapter.generate(messages, [])
    sent = client.calls[0][1]["json"]["messages"]
    assert sent[1]["content"] == ""
    assert sent[1]["tool_calls"] == [{
        "function": {"name": "lookup.value", "arguments": {"key": "x"}}
    }]
    assert sent[2] == {
        "role": "tool",
        "tool_name": "lookup.value",
        "content": "Found.",
    }
