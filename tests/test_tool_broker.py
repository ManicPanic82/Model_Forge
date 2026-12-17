from __future__ import annotations

import json
import threading
import time

import pytest

from model_forge.tools import ToolBroker, ToolCancelled, ToolRegistry, ToolSpec


_OBJECT_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "minLength": 1, "maxLength": 100},
        "limit": {"type": "integer", "minimum": 1, "maximum": 10},
    },
    "required": ["query"],
    "additionalProperties": False,
}


def _broker(tmp_path, handler=None, **overrides):
    registry = ToolRegistry()
    values = {
        "name": "search.local",
        "description": "Search a small local test index.",
        "parameters": _OBJECT_SCHEMA,
        "handler": handler or (lambda args, context: {"matches": [args["query"]]}),
        "permissions": frozenset({"index.read"}),
        "timeout_seconds": 1,
        "max_output_chars": 1024,
        "requires_approval": False,
    }
    values.update(overrides)
    registry.register(ToolSpec(**values))
    return ToolBroker(registry, tmp_path / "audit" / "tools.jsonl")


def test_tool_broker_executes_only_registered_and_valid_calls(tmp_path):
    broker = _broker(tmp_path)
    result = broker.execute(
        "search.local",
        {"query": "orion", "limit": 3},
        granted_permissions={"index.read"},
        call_id="call-001",
    )
    assert result.status == "completed"
    assert result.call_id == "call-001"
    assert result.output == {"matches": ["orion"]}


@pytest.mark.parametrize(
    ("name", "arguments", "permissions", "expected"),
    [
        ("not.registered", {"query": "x"}, {"index.read"}, "not registered"),
        ("search.local", {"query": ""}, {"index.read"}, "shorter"),
        ("search.local", {"query": "x", "unexpected": True}, {"index.read"}, "not an allowed"),
        ("search.local", {"query": "x"}, set(), "Missing permission"),
        ("search.local", ["x"], {"index.read"}, "JSON object"),
    ],
)
def test_tool_broker_rejects_unsafe_calls(tmp_path, name, arguments, permissions, expected):
    result = _broker(tmp_path).execute(
        name, arguments, granted_permissions=permissions
    )
    assert result.status in {"rejected", "denied"}
    assert expected in result.error


def test_tool_broker_requires_explicit_approval_for_sensitive_tools(tmp_path):
    broker = _broker(tmp_path, requires_approval=True)
    denied = broker.execute(
        "search.local", {"query": "x"}, granted_permissions={"index.read"}
    )
    assert denied.status == "denied"
    approved = broker.execute(
        "search.local",
        {"query": "x"},
        granted_permissions={"index.read"},
        approval=lambda spec, args: spec.name == "search.local" and args["query"] == "x",
    )
    assert approved.status == "completed"


def test_tool_broker_enforces_timeout_and_cooperative_cancellation(tmp_path):
    started = threading.Event()

    def slow(args, context):
        started.set()
        while True:
            context.check_cancelled()
            time.sleep(0.01)

    result = _broker(tmp_path, handler=slow, timeout_seconds=0.1).execute(
        "search.local", {"query": "slow"}, granted_permissions={"index.read"}
    )
    assert started.is_set()
    assert result.status == "timeout"


def test_tool_broker_observes_external_cancellation(tmp_path):
    started = threading.Event()
    cancel = threading.Event()

    def slow(args, context):
        started.set()
        while True:
            context.check_cancelled()
            time.sleep(0.01)

    def cancel_soon():
        assert started.wait(1)
        cancel.set()

    threading.Thread(target=cancel_soon, daemon=True).start()
    result = _broker(tmp_path, handler=slow, timeout_seconds=2).execute(
        "search.local",
        {"query": "cancel"},
        granted_permissions={"index.read"},
        cancel_event=cancel,
    )
    assert result.status == "cancelled"


def test_tool_broker_bounds_and_redacts_audit_output(tmp_path):
    broker = _broker(
        tmp_path,
        handler=lambda args, context: {
            "message": "Bearer abcdefghijklmnopqrstuvwxyz",
            "api_token": "do-not-log",
            "large": "x" * 3000,
        },
        max_output_chars=256,
    )
    result = broker.execute(
        "search.local",
        {"query": "private", "limit": 1},
        granted_permissions={"index.read"},
    )
    assert result.status == "completed"
    assert result.output["truncated"] is True
    assert "do-not-log" not in json.dumps(result.output)
    audit = (tmp_path / "audit" / "tools.jsonl").read_text(encoding="utf-8")
    assert "do-not-log" not in audit
    assert "abcdefghijklmnopqrstuvwxyz" not in audit
    assert "output_sha256" in audit
    records = [json.loads(line) for line in audit.splitlines()]
    assert records[0]["status"] == "started"
    assert records[-1]["status"] == "completed"


def test_tool_registry_rejects_unsupported_schema_keywords(tmp_path):
    registry = ToolRegistry()
    with pytest.raises(ValueError, match="Unsupported JSON Schema"):
        registry.register(ToolSpec(
            name="unsafe",
            description="invalid schema",
            parameters={"type": "object", "properties": {}, "patternProperties": {}},
            handler=lambda args, context: None,
        ))


def test_tool_broker_rejects_non_json_arguments_and_results(tmp_path):
    broker = _broker(tmp_path, handler=lambda args, context: object())
    invalid_args = broker.execute(
        "search.local",
        {"query": object()},
        granted_permissions={"index.read"},
    )
    assert invalid_args.status == "rejected"
    invalid_result = broker.execute(
        "search.local",
        {"query": "valid"},
        granted_permissions={"index.read"},
    )
    assert invalid_result.status == "failed"


def test_tool_context_cancellation_raises_a_typed_error():
    event = threading.Event()
    event.set()
    context = __import__(
        "model_forge.tools", fromlist=["ToolExecutionContext"]
    ).ToolExecutionContext(event, time.monotonic() + 1)
    with pytest.raises(ToolCancelled):
        context.check_cancelled()


def test_tool_broker_rejects_circular_arguments_without_crashing_audit(tmp_path):
    broker = _broker(tmp_path)
    arguments = {"query": "circular"}
    arguments["extra"] = arguments
    result = broker.execute(
        "search.local", arguments, granted_permissions={"index.read"}
    )
    assert result.status == "rejected"
    audit = (tmp_path / "audit" / "tools.jsonl").read_text(encoding="utf-8")
    assert "CIRCULAR_REFERENCE" in audit


def test_tool_broker_rejects_circular_and_deep_tool_results(tmp_path):
    circular = {}
    circular["self"] = circular
    result = _broker(tmp_path, handler=lambda args, context: circular).execute(
        "search.local", {"query": "cycle"}, granted_permissions={"index.read"}
    )
    assert result.status == "failed"
    deep = "leaf"
    for _ in range(40):
        deep = {"nested": deep}
    result = _broker(tmp_path, handler=lambda args, context: deep).execute(
        "search.local", {"query": "deep"}, granted_permissions={"index.read"}
    )
    assert result.status == "failed"


def test_parse_tool_call_accepts_standard_function_envelope():
    from model_forge.tools import parse_tool_call

    call = parse_tool_call({
        "id": "call-1",
        "type": "function",
        "function": {
            "name": "search.local",
            "arguments": '{"query":"orion","limit":2}',
        },
    })
    assert call.id == "call-1"
    assert call.name == "search.local"
    assert call.arguments == {"query": "orion", "limit": 2}


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        {"id": "x", "type": "function", "function": {"name": "Bad Name", "arguments": "{}"}},
        {"id": "x", "type": "function", "function": {"name": "valid", "arguments": "{bad"}},
        {"id": "x", "type": "function", "function": {"name": "valid", "arguments": "NaN"}},
        {"id": "x", "type": "function", "function": {"name": "valid", "arguments": "[]"}},
    ],
)
def test_parse_tool_call_rejects_malformed_envelopes(payload):
    from model_forge.tools import ToolCallParseError, parse_tool_call

    with pytest.raises(ToolCallParseError):
        parse_tool_call(payload)


def test_parse_tool_calls_rejects_duplicate_ids_and_excess_calls():
    from model_forge.tools import ToolCallParseError, parse_tool_calls

    call = {
        "id": "duplicate",
        "type": "function",
        "function": {"name": "search.local", "arguments": '{"query":"x"}'},
    }
    with pytest.raises(ToolCallParseError, match="unique"):
        parse_tool_calls([call, call])
    with pytest.raises(ToolCallParseError, match="at most"):
        parse_tool_calls([call, {**call, "id": "second"}], max_calls=1)


def test_tool_broker_executes_parsed_call_with_permissions(tmp_path):
    from model_forge.tools import parse_tool_call

    call = parse_tool_call({
        "id": "call-parsed",
        "type": "function",
        "function": {"name": "search.local", "arguments": '{"query":"forge"}'},
    })
    result = _broker(tmp_path).execute(
        call.name,
        call.arguments,
        call_id=call.id,
        granted_permissions={"index.read"},
    )
    assert result.call_id == "call-parsed"
    assert result.status == "completed"


def test_tool_call_parser_rejects_duplicate_json_keys():
    from model_forge.tools import ToolCallParseError, parse_tool_call

    with pytest.raises(ToolCallParseError, match="Duplicate JSON object key"):
        parse_tool_call({
            "id": "duplicate-key",
            "type": "function",
            "function": {
                "name": "search.local",
                "arguments": '{"query":"first","query":"second"}',
            },
        })


def test_tool_audit_redacts_secrets_embedded_in_error_and_text_values(tmp_path):
    broker = _broker(
        tmp_path,
        handler=lambda args, context: {"message": "token=do-not-log"},
    )
    result = broker.execute(
        "search.local",
        {"query": "redaction"},
        granted_permissions={"index.read"},
    )
    assert result.status == "completed"
    assert "do-not-log" not in json.dumps(result.output)
    audit = (tmp_path / "audit" / "tools.jsonl").read_text(encoding="utf-8")
    assert "do-not-log" not in audit
