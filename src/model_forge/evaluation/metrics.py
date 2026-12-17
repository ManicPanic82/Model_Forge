"""Deterministic text, JSON and function-call evaluation metrics."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from typing import Any

from model_forge.tools.broker import validate_tool_arguments
from model_forge.tools.calls import ToolCall


def normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(normalized.split())


def _tokens(value: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", normalize_text(value), flags=re.UNICODE)


def token_f1(prediction: str, reference: str) -> float:
    predicted = Counter(_tokens(prediction))
    expected = Counter(_tokens(reference))
    if not predicted and not expected:
        return 1.0
    overlap = sum((predicted & expected).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(predicted.values())
    recall = overlap / sum(expected.values())
    return 2 * precision * recall / (precision + recall)


def rouge_l_f1(prediction: str, reference: str) -> float:
    predicted = _tokens(prediction)
    expected = _tokens(reference)
    if not predicted and not expected:
        return 1.0
    if not predicted or not expected:
        return 0.0
    if len(predicted) > 4096 or len(expected) > 4096:
        predicted = predicted[:4096]
        expected = expected[:4096]
    if len(expected) > len(predicted):
        predicted, expected = expected, predicted
    previous = [0] * (len(expected) + 1)
    for token in predicted:
        current = [0]
        for index, expected_token in enumerate(expected, start=1):
            if token == expected_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[index - 1]))
        previous = current
    lcs = previous[-1]
    precision = lcs / len(predicted)
    recall = lcs / len(expected)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def score_text(prediction: str, reference: str) -> dict[str, float]:
    return {
        "exact_match": float(normalize_text(prediction) == normalize_text(reference)),
        "token_f1": token_f1(prediction, reference),
        "rouge_l_f1": rouge_l_f1(prediction, reference),
    }


def score_json(prediction: str, expected: Any) -> dict[str, Any]:
    try:
        parsed = json.loads(
            prediction,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"Non-standard JSON constant {value!r} is not allowed.")
            ),
        )
        valid = True
    except (json.JSONDecodeError, TypeError, ValueError, RecursionError):
        parsed = None
        valid = False
    return {
        "json_valid": float(valid),
        "json_exact_match": float(valid and parsed == expected),
    }


def score_tool_calls(
    actual: list[ToolCall],
    expected: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> dict[str, float]:
    available_names: set[str] = set()
    for definition in tools:
        function = definition.get("function", definition)
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            available_names.add(function["name"])
    schema_by_name: dict[str, dict[str, Any]] = {}
    for definition in tools:
        function = definition.get("function", definition)
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        schema = function.get("parameters")
        if isinstance(name, str) and isinstance(schema, dict):
            schema_by_name[name] = schema
    actual_names = [call.name for call in actual]
    expected_names = [call["name"] for call in expected]
    name_matches = sum(
        actual_names[index] == expected_names[index]
        for index in range(min(len(actual_names), len(expected_names)))
    )
    argument_matches = sum(
        actual[index].arguments == expected[index].get("arguments", {})
        for index in range(min(len(actual), len(expected)))
        if actual_names[index] == expected_names[index]
    )
    comparison_count = max(len(actual), len(expected))
    schema_valid_count = 0
    for call in actual:
        schema = schema_by_name.get(call.name)
        if schema is None:
            continue
        try:
            if not validate_tool_arguments(call.arguments, schema):
                schema_valid_count += 1
        except (TypeError, ValueError, KeyError):
            continue
    return {
        "tool_selection_accuracy": (
            name_matches / comparison_count if comparison_count else 1.0
        ),
        "tool_argument_exact_match": (
            argument_matches / comparison_count if comparison_count else 1.0
        ),
        "tool_call_exact_match": float(
            actual_names == expected_names
            and [call.arguments for call in actual]
            == [item.get("arguments", {}) for item in expected]
        ),
        "tool_schema_available": float(
            all(name in available_names for name in actual_names)
        ),
        "tool_argument_schema_valid": (
            schema_valid_count / comparison_count if comparison_count else 1.0
        ),
    }
