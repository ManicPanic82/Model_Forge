"""Parse standard function-call envelopes into a safe, normalized representation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from model_forge.tools.broker import (
    ToolBrokerError,
    _MAX_ARGUMENT_BYTES,
    _TOOL_NAME,
    _json_size,
)


class ToolCallParseError(ValueError):
    """A model-produced tool-call envelope is malformed or exceeds limits."""


@dataclass(frozen=True)
class ToolCall:
    """A parsed function call. Parsing never grants permission or executes it."""

    id: str
    name: str
    arguments: dict[str, Any]


def _reject_nonstandard_constant(value: str) -> None:
    raise ValueError(f"Non-standard JSON constant {value!r} is not allowed.")


def _unique_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON object key {key!r} is not allowed.")
        result[key] = value
    return result


def parse_tool_call(payload: Any) -> ToolCall:
    """Parse one OpenAI-compatible function call without trusting its contents."""
    if not isinstance(payload, dict):
        raise ToolCallParseError("Tool call must be a JSON object.")
    call_id = payload.get("id")
    if not isinstance(call_id, str) or not 1 <= len(call_id) <= 128:
        raise ToolCallParseError("Tool call requires an ID between 1 and 128 characters.")
    if payload.get("type") != "function":
        raise ToolCallParseError("Only function tool calls are supported.")
    function = payload.get("function")
    if not isinstance(function, dict):
        raise ToolCallParseError("Tool call function details are missing.")
    name = function.get("name")
    if not isinstance(name, str) or not _TOOL_NAME.fullmatch(name):
        raise ToolCallParseError("Tool call function name is invalid.")
    raw_arguments = function.get("arguments")
    if isinstance(raw_arguments, str):
        try:
            encoded_length = len(raw_arguments.encode("utf-8"))
        except UnicodeEncodeError as exc:
            raise ToolCallParseError("Tool call arguments contain invalid Unicode.") from exc
        if encoded_length > _MAX_ARGUMENT_BYTES:
            raise ToolCallParseError("Tool call arguments exceed the 64 KiB safety limit.")
        try:
            arguments = json.loads(
                raw_arguments,
                parse_constant=_reject_nonstandard_constant,
                object_pairs_hook=_unique_object_pairs,
            )
        except (json.JSONDecodeError, ValueError, RecursionError) as exc:
            raise ToolCallParseError(f"Tool call arguments are not valid JSON: {exc}") from exc
    else:
        arguments = raw_arguments
    if not isinstance(arguments, dict):
        raise ToolCallParseError("Tool call arguments must decode to a JSON object.")
    try:
        if _json_size(arguments) > _MAX_ARGUMENT_BYTES:
            raise ToolCallParseError("Tool call arguments exceed the 64 KiB safety limit.")
    except (ToolBrokerError, RecursionError) as exc:
        raise ToolCallParseError(f"Tool call arguments are invalid: {exc}") from exc
    return ToolCall(call_id, name, arguments)


def parse_tool_calls(payloads: Any, *, max_calls: int = 8) -> list[ToolCall]:
    """Parse a bounded list of calls and reject duplicate invocation IDs."""
    if not isinstance(payloads, list):
        raise ToolCallParseError("Tool calls must be supplied as a list.")
    if not 1 <= max_calls <= 32:
        raise ValueError("Maximum calls must be between 1 and 32.")
    if len(payloads) > max_calls:
        raise ToolCallParseError(f"A response may contain at most {max_calls} tool calls.")
    calls = [parse_tool_call(item) for item in payloads]
    identifiers = [call.id for call in calls]
    if len(set(identifiers)) != len(identifiers):
        raise ToolCallParseError("Tool call IDs must be unique within one assistant response.")
    return calls
