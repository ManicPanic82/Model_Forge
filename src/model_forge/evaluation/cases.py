"""Load and validate portable JSONL evaluation datasets."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EvaluationCase:
    case_id: str
    category: str
    messages: list[dict[str, Any]]
    expected_text: str | None = None
    expected_json: Any = None
    has_expected_json: bool = False
    expected_tool_calls: list[dict[str, Any]] | None = None
    tools: list[dict[str, Any]] | None = None


@dataclass(frozen=True)
class EvaluationDataset:
    cases: tuple[EvaluationCase, ...]
    source_path: str
    source_sha256: str


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-standard JSON constant {value!r} is not allowed.")


def load_evaluation_dataset(path: str | Path, *, max_cases: int = 10_000) -> EvaluationDataset:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Evaluation dataset does not exist: {source}")
    if source.suffix.lower() not in {".jsonl", ".ndjson"}:
        raise ValueError("Evaluation datasets must be JSONL or NDJSON files.")
    if not 1 <= max_cases <= 100_000:
        raise ValueError("Maximum evaluation cases must be between 1 and 100,000.")

    digest = hashlib.sha256()
    cases: list[EvaluationCase] = []
    seen_ids: set[str] = set()
    with source.open("rb") as raw:
        for line_number, raw_line in enumerate(raw, start=1):
            digest.update(raw_line)
            if not raw_line.strip():
                continue
            if len(raw_line) > 2 * 1024 * 1024:
                raise ValueError(f"Evaluation line {line_number} exceeds the 2 MiB limit.")
            try:
                record = json.loads(
                    raw_line.decode("utf-8"),
                    parse_constant=_reject_constant,
                )
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"Evaluation line {line_number} is invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Evaluation line {line_number} must be a JSON object.")
            case_id = record.get("id", record.get("case_id", f"line-{line_number}"))
            if not isinstance(case_id, str) or not case_id.strip() or len(case_id) > 128:
                raise ValueError(f"Evaluation line {line_number} has an invalid case ID.")
            if case_id in seen_ids:
                raise ValueError(f"Evaluation line {line_number} repeats case ID {case_id!r}.")
            category = record.get("category", "general")
            if not isinstance(category, str) or not category.strip() or len(category) > 128:
                raise ValueError(f"Evaluation line {line_number} has an invalid category.")
            messages = record.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"Evaluation case {case_id!r} requires a non-empty messages list.")
            for message in messages:
                if not isinstance(message, dict) or message.get("role") not in {
                    "system", "developer", "user", "assistant", "tool"
                }:
                    raise ValueError(f"Evaluation case {case_id!r} has a malformed message.")
                content = message.get("content")
                if content is not None and not isinstance(content, str):
                    raise ValueError(
                        f"Evaluation case {case_id!r} only supports text message content."
                    )

            expected_text = record.get("expected_text")
            if expected_text is None and isinstance(record.get("expected"), str):
                expected_text = record["expected"]
            if expected_text is not None and not isinstance(expected_text, str):
                raise ValueError(f"Evaluation case {case_id!r} expected_text must be a string.")
            expected_json = record.get("expected_json")
            if isinstance(expected_json, str):
                try:
                    expected_json = json.loads(expected_json, parse_constant=_reject_constant)
                except (json.JSONDecodeError, ValueError) as exc:
                    raise ValueError(
                        f"Evaluation case {case_id!r} expected_json is invalid: {exc}"
                    ) from exc
            expected_calls = record.get("expected_tool_calls")
            if expected_calls is not None:
                if not isinstance(expected_calls, list) or any(
                    not isinstance(call, dict)
                    or not isinstance(call.get("name"), str)
                    or not isinstance(call.get("arguments", {}), dict)
                    for call in expected_calls
                ):
                    raise ValueError(
                        f"Evaluation case {case_id!r} expected_tool_calls must contain "
                        "name/arguments objects."
                    )
            tools = record.get("tools")
            if tools is not None and (
                not isinstance(tools, list) or any(not isinstance(tool, dict) for tool in tools)
            ):
                raise ValueError(f"Evaluation case {case_id!r} tools must be a list of objects.")
            if expected_text is None and "expected_json" not in record and expected_calls is None:
                raise ValueError(
                    f"Evaluation case {case_id!r} requires expected_text, expected_json "
                    "or expected_tool_calls."
                )
            seen_ids.add(case_id)
            cases.append(EvaluationCase(
                case_id=case_id,
                category=category,
                messages=messages,
                expected_text=expected_text,
                expected_json=expected_json,
                has_expected_json="expected_json" in record,
                expected_tool_calls=expected_calls,
                tools=tools or [],
            ))
            if len(cases) > max_cases:
                raise ValueError(f"Evaluation dataset exceeds the {max_cases:,}-case limit.")
    if not cases:
        raise ValueError("Evaluation dataset contains no non-empty records.")
    return EvaluationDataset(tuple(cases), str(source), digest.hexdigest())
