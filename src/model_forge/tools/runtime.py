"""Conversation orchestration that routes model tool calls through ToolBroker only."""

from __future__ import annotations

import json
import threading
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from model_forge.tools.broker import ToolBroker, ToolExecutionResult, ToolSpec
from model_forge.tools.calls import ToolCallParseError, parse_tool_calls


class GenerationAdapter(Protocol):
    """Adapter boundary for a model backend that returns normalized assistant messages."""

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        cancel_event: threading.Event | None,
    ) -> dict[str, Any]:
        """Generate one normalized assistant message."""


@dataclass(frozen=True)
class ConversationResult:
    status: str
    messages: list[dict[str, Any]]
    tool_calls_processed: int
    tool_rounds: int
    error: str | None = None


def _tool_result_message(call_id: str, name: str, result: ToolExecutionResult) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "name": name,
        "content": json.dumps(result.to_dict(), ensure_ascii=False, allow_nan=False),
    }


class ToolConversationRuntime:
    """Run a bounded conversation while enforcing the broker for every model tool call."""

    def __init__(self, broker: ToolBroker, registry: Any) -> None:
        self._broker = broker
        self._registry = registry

    def run(
        self,
        messages: list[dict[str, Any]],
        generator: GenerationAdapter,
        *,
        granted_permissions: set[str] | frozenset[str] = frozenset(),
        approval: Callable[[ToolSpec, dict[str, Any]], bool] | None = None,
        cancel_event: threading.Event | None = None,
        max_tool_rounds: int = 4,
        max_tool_calls: int = 16,
    ) -> ConversationResult:
        if not isinstance(messages, list) or any(
            not isinstance(item, dict) or item.get("role") not in {
                "system", "developer", "user", "assistant", "tool"
            }
            for item in messages
        ):
            raise ValueError("Conversation history must be a list of messages with supported roles.")
        if not 0 <= max_tool_rounds <= 16 or not 1 <= max_tool_calls <= 64:
            raise ValueError("Conversation tool limits are outside the supported safety bounds.")

        conversation = deepcopy(messages)
        tool_schemas = self._registry.definitions()
        executed = 0
        rounds = 0
        seen_call_ids: set[str] = set()

        while True:
            if cancel_event is not None and cancel_event.is_set():
                return ConversationResult("cancelled", conversation, executed, rounds)
            try:
                assistant = generator.generate(conversation, tool_schemas, cancel_event)
            except Exception as exc:
                if cancel_event is not None and cancel_event.is_set():
                    return ConversationResult("cancelled", conversation, executed, rounds)
                return ConversationResult(
                    "generation_failed", conversation, executed, rounds,
                    f"{type(exc).__name__}: {exc}",
                )
            if not isinstance(assistant, dict) or assistant.get("role") != "assistant":
                return ConversationResult(
                    "invalid_model_response", conversation, executed, rounds,
                    "Generation adapter must return one assistant message object.",
                )
            if cancel_event is not None and cancel_event.is_set():
                return ConversationResult("cancelled", conversation, executed, rounds)
            content = assistant.get("content")
            if content is not None and not isinstance(content, str):
                return ConversationResult(
                    "invalid_model_response", conversation, executed, rounds,
                    "Assistant content must be text or null.",
                )
            calls_payload = assistant.get("tool_calls")
            if not calls_payload:
                content = assistant.get("content")
                if content is not None and not isinstance(content, str):
                    return ConversationResult(
                        "invalid_model_response", conversation, executed, rounds,
                        "Assistant content must be text or null.",
                    )
                conversation.append(assistant)
                return ConversationResult("completed", conversation, executed, rounds)

            try:
                calls = parse_tool_calls(calls_payload, max_calls=8)
            except ToolCallParseError as exc:
                return ConversationResult(
                    "invalid_tool_call", conversation, executed, rounds, str(exc)
                )
            if rounds >= max_tool_rounds:
                return ConversationResult(
                    "tool_round_limit", conversation, executed, rounds,
                    f"Maximum of {max_tool_rounds} tool-call rounds reached.",
                )
            if executed + len(calls) > max_tool_calls:
                return ConversationResult(
                    "tool_call_limit", conversation, executed, rounds,
                    f"Maximum of {max_tool_calls} tool calls reached.",
                )
            if any(call.id in seen_call_ids for call in calls):
                return ConversationResult(
                    "invalid_tool_call", conversation, executed, rounds,
                    "A tool call ID was reused across conversation rounds.",
                )

            conversation.append(assistant)
            rounds += 1
            for call in calls:
                seen_call_ids.add(call.id)
                result = self._broker.execute(
                    call.name,
                    call.arguments,
                    granted_permissions=granted_permissions,
                    approval=approval,
                    cancel_event=cancel_event,
                    call_id=call.id,
                )
                conversation.append(_tool_result_message(call.id, call.name, result))
                executed += 1
                if cancel_event is not None and cancel_event.is_set():
                    return ConversationResult("cancelled", conversation, executed, rounds)

            # Continue generation after both successful and rejected tool results.
