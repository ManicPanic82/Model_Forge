from __future__ import annotations

import json

from model_forge.tools import ToolBroker, ToolConversationRuntime, ToolRegistry, ToolSpec


def _runtime(tmp_path, handler):
    registry = ToolRegistry()
    registry.register(ToolSpec(
        name="lookup.value",
        description="Look up a value in a local test dictionary.",
        parameters={
            "type": "object",
            "properties": {"key": {"type": "string", "minLength": 1}},
            "required": ["key"],
            "additionalProperties": False,
        },
        handler=handler,
        permissions=frozenset({"lookup.read"}),
    ))
    broker = ToolBroker(registry, tmp_path / "audit.jsonl")
    return ToolConversationRuntime(broker, registry)


class SequenceGenerator:
    def __init__(self, responses):
        self.responses = list(responses)
        self.seen = []

    def generate(self, messages, tools, cancel_event):
        self.seen.append((list(messages), list(tools)))
        return self.responses.pop(0)


def _call(call_id="call-1", key="meaning"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "lookup.value", "arguments": {"key": key}},
    }


def test_runtime_routes_calls_through_broker_then_continues(tmp_path):
    executions = []

    def handler(arguments, context):
        executions.append(arguments["key"])
        return {"value": f"result:{arguments['key']}"}

    runtime = _runtime(tmp_path, handler)
    generator = SequenceGenerator([
        {"role": "assistant", "content": None, "tool_calls": [_call()]},
        {"role": "assistant", "content": "The lookup returned the answer."},
    ])

    result = runtime.run(
        [{"role": "user", "content": "Look up meaning."}],
        generator,
        granted_permissions={"lookup.read"},
    )

    assert result.status == "completed"
    assert result.tool_calls_processed == 1
    assert result.tool_rounds == 1
    assert executions == ["meaning"]
    assert [message["role"] for message in result.messages] == [
        "user", "assistant", "tool", "assistant"
    ]
    tool_result = json.loads(result.messages[2]["content"])
    assert tool_result["status"] == "completed"
    assert generator.seen[0][1][0]["function"]["name"] == "lookup.value"
    assert "result:meaning" in result.messages[2]["content"]


def test_runtime_returns_permission_denial_to_model_without_executing(tmp_path):
    executions = []

    def handler(arguments, context):
        executions.append(arguments)
        return {"value": "secret"}

    runtime = _runtime(tmp_path, handler)
    generator = SequenceGenerator([
        {"role": "assistant", "content": None, "tool_calls": [_call()]},
        {"role": "assistant", "content": "I cannot access that tool."},
    ])

    result = runtime.run(
        [{"role": "user", "content": "Look up meaning."}],
        generator,
        granted_permissions=set(),
    )

    assert result.status == "completed"
    assert executions == []
    assert json.loads(result.messages[2]["content"])["status"] == "denied"


def test_runtime_never_executes_malformed_or_unregistered_calls(tmp_path):
    executions = []
    runtime = _runtime(tmp_path, lambda args, context: executions.append(args))
    generator = SequenceGenerator([
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "bad",
            "type": "function",
            "function": {"name": "not.registered", "arguments": "{}"},
        }]},
        {"role": "assistant", "content": "That tool is unavailable."},
    ])
    result = runtime.run(
        [{"role": "user", "content": "Run something."}],
        generator,
        granted_permissions={"lookup.read"},
    )
    assert result.status == "completed"
    assert executions == []
    assert json.loads(result.messages[2]["content"])["status"] == "rejected"


def test_runtime_enforces_round_and_total_call_limits(tmp_path):
    runtime = _runtime(tmp_path, lambda args, context: {"ok": True})
    generator = SequenceGenerator([
        {"role": "assistant", "content": None, "tool_calls": [_call("one")]},
        {"role": "assistant", "content": None, "tool_calls": [_call("two")]},
    ])
    result = runtime.run(
        [{"role": "user", "content": "Loop."}],
        generator,
        granted_permissions={"lookup.read"},
        max_tool_rounds=1,
    )
    assert result.status == "tool_round_limit"
    assert result.tool_calls_processed == 1
    assert result.tool_rounds == 1


def test_runtime_rejects_reused_call_ids_across_rounds(tmp_path):
    runtime = _runtime(tmp_path, lambda args, context: {"ok": True})
    generator = SequenceGenerator([
        {"role": "assistant", "content": None, "tool_calls": [_call("same")]},
        {"role": "assistant", "content": None, "tool_calls": [_call("same")]},
    ])
    result = runtime.run(
        [{"role": "user", "content": "Loop."}],
        generator,
        granted_permissions={"lookup.read"},
    )
    assert result.status == "invalid_tool_call"
    assert result.tool_calls_processed == 1


def test_runtime_honors_cancellation_after_generation_before_tool_execution(tmp_path):
    import threading

    executions = []
    cancel = threading.Event()

    class CancellingGenerator:
        def generate(self, messages, tools, cancel_event):
            cancel.set()
            return {"role": "assistant", "content": None, "tool_calls": [_call()]}

    runtime = _runtime(tmp_path, lambda args, context: executions.append(args))
    result = runtime.run(
        [{"role": "user", "content": "Look up meaning."}],
        CancellingGenerator(),
        granted_permissions={"lookup.read"},
        cancel_event=cancel,
    )
    assert result.status == "cancelled"
    assert executions == []


def test_runtime_maps_cancelled_generation_to_cancelled_status(tmp_path):
    import threading

    cancel = threading.Event()

    class CancelledGenerator:
        def generate(self, messages, tools, cancel_event):
            cancel.set()
            raise InterruptedError("cancelled request")

    runtime = _runtime(tmp_path, lambda args, context: {"ok": True})
    result = runtime.run(
        [{"role": "user", "content": "Cancel."}],
        CancelledGenerator(),
        cancel_event=cancel,
    )
    assert result.status == "cancelled"
