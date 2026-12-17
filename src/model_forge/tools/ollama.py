"""Ollama chat adapter returning normalized assistant messages for ToolConversationRuntime."""

from __future__ import annotations

from copy import deepcopy
from typing import Any
from urllib.parse import urlparse
import threading
import uuid


class OllamaGenerationAdapter:
    """Use Ollama's local /api/chat endpoint as a normalized generation adapter."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "",
        *,
        timeout_seconds: float = 180.0,
        options: dict[str, Any] | None = None,
        client: Any = None,
    ) -> None:
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("Ollama endpoint must be an absolute HTTP or HTTPS URL.")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Ollama endpoint must not contain credentials, query or fragment data.")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("An Ollama model name is required.")
        if not 1 <= timeout_seconds <= 600:
            raise ValueError("Ollama request timeout must be between 1 and 600 seconds.")
        if options is not None and not isinstance(options, dict):
            raise ValueError("Ollama options must be a JSON object.")
        self.base_url = base_url.rstrip("/")
        self.model = model.strip()
        self.timeout_seconds = timeout_seconds
        self.options = deepcopy(options or {})
        self._client = client
        self._owns_client = client is None
        if self._client is None:
            try:
                import httpx
            except ImportError as exc:
                raise RuntimeError(
                    "Ollama generation requires the optional ollama-runtime extra. "
                    'Install it with: python -m pip install -e ".[ollama-runtime]".'
                ) from exc
            self._client = httpx.Client(timeout=timeout_seconds)

    @staticmethod
    def _ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Translate the broker's normalized messages to Ollama's native chat shape."""
        converted: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role")
            if role == "tool":
                converted.append({
                    "role": "tool",
                    "tool_name": message.get("tool_name") or message.get("name"),
                    "content": message.get("content", ""),
                })
                continue
            item: dict[str, Any] = {"role": role}
            if "content" in message:
                item["content"] = message["content"] if message["content"] is not None else ""
            if "images" in message:
                item["images"] = message["images"]
            if "thinking" in message:
                item["thinking"] = message["thinking"]
            calls = message.get("tool_calls")
            if calls:
                native_calls = []
                for call in calls:
                    function = call.get("function") if isinstance(call, dict) else None
                    if not isinstance(function, dict) or not isinstance(function.get("name"), str):
                        raise ValueError("Conversation contains a malformed normalized tool call.")
                    native_calls.append({
                        "function": {
                            "name": function["name"],
                            "arguments": function.get("arguments", {}),
                        }
                    })
                item["tool_calls"] = native_calls
            converted.append(item)
        return converted

    @staticmethod
    def _normalise_tool_calls(tool_calls: list[Any]) -> list[dict[str, Any]]:
        """Add stable call IDs and OpenAI-compatible envelopes to Ollama native calls."""
        normalized = []
        for index, call in enumerate(tool_calls):
            if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
                raise RuntimeError(f"Ollama returned malformed tool call {index}.")
            function = call["function"]
            name = function.get("name")
            if not isinstance(name, str) or not name.strip():
                raise RuntimeError(f"Ollama tool call {index} has no function name.")
            call_id = call.get("id")
            if not isinstance(call_id, str) or not call_id:
                call_id = f"ollama-{uuid.uuid4().hex}"
            normalized.append({
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": function.get("arguments", {}),
                },
            })
        return normalized

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Ollama generation cancelled before request.")
        body: dict[str, Any] = {
            "model": self.model,
            "messages": self._ollama_messages(messages),
            "stream": False,
            "options": deepcopy(self.options),
        }
        if tools:
            body["tools"] = deepcopy(tools)
        try:
            response = self._client.post(
                f"{self.base_url}/api/chat",
                json=body,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            raise RuntimeError(f"Ollama chat request failed: {type(exc).__name__}: {exc}") from exc
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Ollama generation cancelled after response.")
        if not isinstance(payload, dict) or not isinstance(payload.get("message"), dict):
            raise RuntimeError("Ollama returned a response without a message object.")
        message = payload["message"]
        if message.get("role") != "assistant":
            raise RuntimeError("Ollama returned a non-assistant message.")
        content = message.get("content")
        tool_calls = message.get("tool_calls", [])
        if content is not None and not isinstance(content, str):
            raise RuntimeError("Ollama assistant content must be text or null.")
        if not isinstance(tool_calls, list):
            raise RuntimeError("Ollama tool_calls response must be a list.")
        result: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            result["tool_calls"] = self._normalise_tool_calls(tool_calls)
        return result

    def close(self) -> None:
        """Close an internally created HTTP client."""
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> "OllamaGenerationAdapter":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
