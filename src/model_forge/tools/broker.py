"""Permission-gated tool execution with bounded inputs, outputs and audit records."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import queue
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable


_TOOL_NAME = re.compile(r"^[a-z][a-z0-9_.-]{0,63}$")
_SECRET_KEY = re.compile(r"(?:password|secret|token|api[_-]?key|authorization|credential)", re.I)
_SECRET_VALUE = re.compile(
    r"(?i)\b(?:bearer\s+)[A-Za-z0-9._~+/=-]{12,}|"
    r"\b(?:hf|sk|ghp|github_pat)_[A-Za-z0-9_]{12,}|"
    r"\b(?:api[_-]?key|token|password|secret|authorization)\s*[:=]\s*"
    r"""["']?[^\s"',;]{6,}"""
)
_MAX_ARGUMENT_BYTES = 64 * 1024
_MAX_SCHEMA_DEPTH = 16


class ToolBrokerError(RuntimeError):
    """A tool call was rejected or could not be safely completed."""


class ToolCancelled(ToolBrokerError):
    """A tool call was cancelled before completion."""


@dataclass(frozen=True)
class ToolSpec:
    """A registered, trusted Python handler exposed through a JSON tool contract."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any], "ToolExecutionContext"], Any] = field(
        repr=False, compare=False
    )
    permissions: frozenset[str] = frozenset()
    timeout_seconds: float = 10.0
    max_output_chars: int = 8_000
    requires_approval: bool = False

    def validate_definition(self) -> None:
        if not _TOOL_NAME.fullmatch(self.name):
            raise ValueError("Tool names must be lowercase identifiers of at most 64 characters.")
        if not self.description.strip():
            raise ValueError(f"Tool '{self.name}' requires a description.")
        if not callable(self.handler):
            raise ValueError(f"Tool '{self.name}' handler must be callable.")
        if any(not isinstance(item, str) or not item.strip() for item in self.permissions):
            raise ValueError("Tool permissions must be non-empty strings.")
        if not 0.05 <= self.timeout_seconds <= 300:
            raise ValueError("Tool timeout must be between 0.05 and 300 seconds.")
        if not 128 <= self.max_output_chars <= 1_000_000:
            raise ValueError("Tool output limit must be between 128 and 1,000,000 characters.")
        _validate_schema_definition(self.parameters, depth=0)


@dataclass(frozen=True)
class ToolExecutionContext:
    """Cooperative cancellation and deadline supplied to trusted tool handlers."""

    cancel_event: threading.Event
    deadline: float

    def check_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise ToolCancelled("Tool execution was cancelled.")
        if time.monotonic() >= self.deadline:
            self.cancel_event.set()
            raise ToolCancelled("Tool execution exceeded its time limit.")


@dataclass(frozen=True)
class ToolExecutionResult:
    call_id: str
    tool_name: str
    status: str
    output: Any = None
    error: str | None = None
    duration_ms: int = 0
    audit_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "status": self.status,
            "output": self.output,
            "error": self.error,
            "duration_ms": self.duration_ms,
            "audit_id": self.audit_id,
        }


def _validate_schema_definition(schema: Any, *, depth: int) -> None:
    if depth > _MAX_SCHEMA_DEPTH or not isinstance(schema, dict):
        raise ValueError("Tool parameter schema must be a bounded JSON Schema object.")
    supported = {
        "type", "properties", "required", "additionalProperties", "items",
        "enum", "minimum", "maximum", "minLength", "maxLength",
        "minItems", "maxItems", "description",
    }
    unknown = set(schema) - supported
    if unknown:
        raise ValueError("Unsupported JSON Schema keywords: " + ", ".join(sorted(unknown)))
    kind = schema.get("type")
    if kind not in {"object", "array", "string", "integer", "number", "boolean", "null"}:
        raise ValueError("Tool schema type must be a supported JSON primitive or object/array.")
    if kind == "object":
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        if not isinstance(properties, dict) or not isinstance(required, list):
            raise ValueError("Object schemas require properties and a required list.")
        if any(not isinstance(key, str) or not key for key in properties):
            raise ValueError("Object schema property names must be non-empty strings.")
        if any(not isinstance(item, str) or item not in properties for item in required):
            raise ValueError("Every required property must be a declared property name.")
        if len(set(required)) != len(required):
            raise ValueError("Required property names must be unique.")
        if not isinstance(schema.get("additionalProperties", False), bool):
            raise ValueError("additionalProperties must be a boolean.")
        for child in properties.values():
            _validate_schema_definition(child, depth=depth + 1)
    if kind == "array" and "items" in schema:
        _validate_schema_definition(schema["items"], depth=depth + 1)
    for key in ("minimum", "maximum"):
        if key in schema and (
            isinstance(schema[key], bool)
            or not isinstance(schema[key], (int, float))
            or not math.isfinite(float(schema[key]))
        ):
            raise ValueError(f"Schema {key} must be a finite number.")
    if "minimum" in schema and "maximum" in schema and schema["minimum"] > schema["maximum"]:
        raise ValueError("Schema minimum cannot exceed maximum.")
    for key in ("minLength", "maxLength", "minItems", "maxItems"):
        if key in schema and (
            isinstance(schema[key], bool) or not isinstance(schema[key], int) or schema[key] < 0
        ):
            raise ValueError(f"Schema {key} must be a non-negative integer.")
    if "minLength" in schema and "maxLength" in schema and schema["minLength"] > schema["maxLength"]:
        raise ValueError("Schema minLength cannot exceed maxLength.")
    if "minItems" in schema and "maxItems" in schema and schema["minItems"] > schema["maxItems"]:
        raise ValueError("Schema minItems cannot exceed maxItems.")
    if "enum" in schema:
        if not isinstance(schema["enum"], list) or not schema["enum"]:
            raise ValueError("Schema enum must be a non-empty list.")
        try:
            json.dumps(schema["enum"], allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("Schema enum values must be JSON-compatible.") from exc


def _schema_errors(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    kind = schema["type"]
    valid = {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "boolean": isinstance(value, bool),
        "null": value is None,
    }[kind]
    if not valid:
        return [f"{path} must be {kind}."]
    errors: list[str] = []
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path} must be one of the declared enum values.")
    if kind == "object":
        properties = schema.get("properties", {})
        for required in schema.get("required", []):
            if required not in value:
                errors.append(f"{path}.{required} is required.")
        if schema.get("additionalProperties", False) is False:
            for key in value:
                if key not in properties:
                    errors.append(f"{path}.{key} is not an allowed property.")
        for key, item in value.items():
            if key in properties:
                errors.extend(_schema_errors(item, properties[key], f"{path}.{key}"))
    elif kind == "array":
        if len(value) < schema.get("minItems", 0):
            errors.append(f"{path} has fewer than {schema['minItems']} items.")
        if len(value) > schema.get("maxItems", 1000):
            errors.append(f"{path} has more than {schema['maxItems']} items.")
        if "items" in schema:
            for index, item in enumerate(value):
                errors.extend(_schema_errors(item, schema["items"], f"{path}[{index}]"))
    elif kind == "string":
        if len(value) < schema.get("minLength", 0):
            errors.append(f"{path} is shorter than the minimum length.")
        if len(value) > schema.get("maxLength", 100_000):
            errors.append(f"{path} exceeds the maximum length.")
    elif kind in {"integer", "number"}:
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path} is below the minimum.")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path} exceeds the maximum.")
    return errors


def validate_tool_arguments(arguments: Any, schema: dict[str, Any]) -> list[str]:
    """Validate model-produced arguments against the broker's bounded JSON Schema subset."""
    _validate_schema_definition(schema, depth=0)
    if schema.get("type") != "object":
        raise ValueError("Tool parameter schemas must have an object root.")
    if not isinstance(arguments, dict):
        return ["$ must be object."]
    return _schema_errors(arguments, schema)


def _redact(
    value: Any,
    *,
    key: str = "",
    depth: int = 0,
    active: set[int] | None = None,
) -> Any:
    if _SECRET_KEY.search(key):
        return "[REDACTED]"
    if depth > 16:
        return "[DEPTH_LIMIT]"
    if isinstance(value, dict):
        active = active if active is not None else set()
        identity = id(value)
        if identity in active:
            return "[CIRCULAR_REFERENCE]"
        active.add(identity)
        try:
            result = {
                str(k): _redact(v, key=str(k), depth=depth + 1, active=active)
                for k, v in list(value.items())[:1000]
            }
            if len(value) > 1000:
                result["[truncated]"] = f"{len(value) - 1000} additional fields omitted"
            return result
        finally:
            active.remove(identity)
    if isinstance(value, (list, tuple)):
        active = active if active is not None else set()
        identity = id(value)
        if identity in active:
            return "[CIRCULAR_REFERENCE]"
        active.add(identity)
        try:
            result = [
                _redact(item, depth=depth + 1, active=active)
                for item in value[:1000]
            ]
            if len(value) > 1000:
                result.append(f"[{len(value) - 1000} additional items omitted]")
            return result
        finally:
            active.remove(identity)
    if isinstance(value, str):
        safe = _SECRET_VALUE.sub("[REDACTED]", value)
        return safe if len(safe) <= 1_000_000 else safe[:1_000_000] + "[TRUNCATED]"
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return _redact(str(value), depth=depth + 1, active=active)

def _assert_json_value(value: Any, *, active=None, depth: int = 0, budget=None) -> None:
    if depth > 32:
        raise ToolBrokerError("Tool result exceeds the maximum JSON nesting depth.")
    budget = budget if budget is not None else [100_000]
    budget[0] -= 1
    if budget[0] < 0:
        raise ToolBrokerError("Tool result contains too many JSON values.")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ToolBrokerError("Tool result contains a non-finite number.")
        return
    if not isinstance(value, (dict, list, tuple)):
        raise ToolBrokerError(
            f"Tool result contains unsupported value type {type(value).__name__}."
        )
    active = active if active is not None else set()
    identity = id(value)
    if identity in active:
        raise ToolBrokerError("Tool result contains a circular reference.")
    active.add(identity)
    try:
        if isinstance(value, dict):
            for key, item in value.items():
                if not isinstance(key, str):
                    raise ToolBrokerError("Tool result object keys must be strings.")
                _assert_json_value(item, active=active, depth=depth + 1, budget=budget)
        else:
            for item in value:
                _assert_json_value(item, active=active, depth=depth + 1, budget=budget)
    finally:
        active.remove(identity)


def _json_size(value: Any) -> int:
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ToolBrokerError(f"Tool arguments must be valid JSON data: {exc}") from exc
    return len(encoded.encode("utf-8"))


class ToolRegistry:
    """In-memory allowlist of explicitly registered tool handlers."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        spec.validate_definition()
        if spec.name in self._tools:
            raise ValueError(f"Tool '{spec.name}' is already registered.")
        self._tools[spec.name] = ToolSpec(
            name=spec.name,
            description=spec.description,
            parameters=copy.deepcopy(spec.parameters),
            handler=spec.handler,
            permissions=frozenset(spec.permissions),
            timeout_seconds=spec.timeout_seconds,
            max_output_chars=spec.max_output_chars,
            requires_approval=spec.requires_approval,
        )

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": copy.deepcopy(spec.parameters),
                },
            }
            for spec in self._tools.values()
        ]


class ToolBroker:
    """Validate, authorise, execute and audit tool calls from untrusted model output."""

    def __init__(self, registry: ToolRegistry, audit_path: str | Path) -> None:
        self._registry = registry
        self._audit_path = Path(audit_path).expanduser().resolve()
        self._audit_lock = threading.Lock()

    def _audit(self, record: dict[str, Any]) -> None:
        payload = json.dumps(
            _redact(record), ensure_ascii=False, allow_nan=False, sort_keys=True
        )
        with self._audit_lock:
            self._audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self._audit_path.open("a", encoding="utf-8") as handle:
                handle.write(payload + "\n")

    def execute(
        self,
        tool_name: str,
        arguments: Any,
        *,
        granted_permissions: set[str] | frozenset[str] = frozenset(),
        approval: Callable[[ToolSpec, dict[str, Any]], bool] | None = None,
        cancel_event: threading.Event | None = None,
        call_id: str | None = None,
    ) -> ToolExecutionResult:
        started = time.monotonic()
        audit_id = uuid.uuid4().hex
        invocation_id = call_id if isinstance(call_id, str) and 0 < len(call_id) <= 128 else uuid.uuid4().hex
        spec = self._registry.get(tool_name)

        def reject(message: str, status: str = "rejected") -> ToolExecutionResult:
            duration = int((time.monotonic() - started) * 1000)
            self._audit({
                "audit_id": audit_id,
                "call_id": invocation_id,
                "tool_name": tool_name,
                "status": status,
                "error": message,
                "duration_ms": duration,
                "arguments": _redact(arguments),
                "timestamp": datetime.now(UTC).isoformat(),
            })
            return ToolExecutionResult(
                invocation_id, tool_name, status, error=message,
                duration_ms=duration, audit_id=audit_id,
            )

        if spec is None:
            return reject("Tool is not registered in the application allowlist.")
        if not isinstance(arguments, dict):
            return reject("Tool arguments must be a JSON object.")
        try:
            if _json_size(arguments) > _MAX_ARGUMENT_BYTES:
                return reject("Tool arguments exceed the 64 KiB safety limit.")
        except ToolBrokerError as exc:
            return reject(str(exc))
        errors = _schema_errors(arguments, spec.parameters)
        if errors:
            return reject("Invalid tool arguments: " + " ".join(errors))
        if not isinstance(granted_permissions, (set, frozenset)) or any(
            not isinstance(item, str) for item in granted_permissions
        ):
            return reject("Granted permissions must be a set of permission names.", "denied")
        missing = set(spec.permissions) - set(granted_permissions)
        if missing:
            return reject("Missing permission(s): " + ", ".join(sorted(missing)), "denied")
        if spec.requires_approval:
            try:
                approved = approval is not None and bool(approval(spec, arguments))
            except Exception as exc:
                return reject(
                    f"Approval could not be confirmed: {type(exc).__name__}: {exc}",
                    "denied",
                )
            if not approved:
                return reject("User approval was not granted.", "denied")
        if cancel_event is not None and cancel_event.is_set():
            return reject("Tool call cancelled before execution.", "cancelled")

        local_cancel = threading.Event()
        deadline = time.monotonic() + spec.timeout_seconds
        context = ToolExecutionContext(local_cancel, deadline)
        result_queue: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)

        def invoke() -> None:
            try:
                context.check_cancelled()
                result_queue.put((True, spec.handler(arguments, context)))
            except Exception as exc:
                result_queue.put((False, exc))

        worker = threading.Thread(
            target=invoke, name=f"model-forge-tool-{spec.name}", daemon=True
        )
        self._audit({
            "audit_id": audit_id,
            "call_id": invocation_id,
            "tool_name": spec.name,
            "status": "started",
            "arguments": _redact(arguments),
            "permissions": sorted(spec.permissions),
            "timestamp": datetime.now(UTC).isoformat(),
        })
        worker.start()
        while True:
            if cancel_event is not None and cancel_event.is_set():
                local_cancel.set()
                return reject("Tool call cancelled.", "cancelled")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                local_cancel.set()
                return reject(f"Tool exceeded its {spec.timeout_seconds:g}-second time limit.", "timeout")
            try:
                succeeded, payload = result_queue.get(timeout=min(0.05, remaining))
                break
            except queue.Empty:
                continue

        duration = int((time.monotonic() - started) * 1000)
        if not succeeded:
            status = (
                "timeout"
                if isinstance(payload, ToolCancelled) and time.monotonic() >= deadline
                else "cancelled" if isinstance(payload, ToolCancelled) else "failed"
            )
            message = str(payload) or type(payload).__name__
            self._audit({
                "audit_id": audit_id,
                "call_id": invocation_id,
                "tool_name": spec.name,
                "status": status,
                "error": message,
                "duration_ms": duration,
                "timestamp": datetime.now(UTC).isoformat(),
            })
            return ToolExecutionResult(
                invocation_id, spec.name, status, error=message,
                duration_ms=duration, audit_id=audit_id,
            )

        try:
            _assert_json_value(payload)
            safe_output = _redact(payload)
            safe_encoded = json.dumps(safe_output, ensure_ascii=False, allow_nan=False)
        except (ToolBrokerError, TypeError, ValueError) as exc:
            return reject(f"Tool returned a non-JSON result: {exc}", "failed")
        if len(safe_encoded) > spec.max_output_chars:
            safe_output = {
                "truncated": True,
                "preview": safe_encoded[: max(0, spec.max_output_chars - 128)],
                "original_characters": len(safe_encoded),
            }
        try:
            self._audit({
                "audit_id": audit_id,
                "call_id": invocation_id,
                "tool_name": spec.name,
                "status": "completed",
                "output_sha256": hashlib.sha256(safe_encoded.encode("utf-8")).hexdigest(),
                "output": safe_output,
                "duration_ms": duration,
                "timestamp": datetime.now(UTC).isoformat(),
            })
        except OSError as exc:
            return ToolExecutionResult(
                invocation_id,
                spec.name,
                "audit_failed",
                output=safe_output,
                error=(
                    "The tool completed, but its audit record could not be saved. "
                    f"Check the audit destination: {exc}"
                ),
                duration_ms=duration,
                audit_id=audit_id,
            )
        return ToolExecutionResult(
            invocation_id, spec.name, "completed", output=safe_output,
            duration_ms=duration, audit_id=audit_id,
        )
