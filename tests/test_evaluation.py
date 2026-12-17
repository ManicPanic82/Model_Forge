from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_forge.evaluation import (
    load_evaluation_dataset,
    rouge_l_f1,
    run_evaluation,
    score_json,
    score_text,
    token_f1,
)


def test_text_metrics_are_normalized_and_bounded():
    assert score_text(" The ANSWER is 42. ", "the answer is 42.")["exact_match"] == 1.0
    assert token_f1("red blue", "red green") == pytest.approx(0.5)
    assert rouge_l_f1("a b c", "a x c") == pytest.approx(2 / 3)
    assert 0.0 <= rouge_l_f1("x " * 5000, "x " * 5000) <= 1.0


def test_json_metrics_require_valid_json_and_compare_structures():
    assert score_json('{"ok": true}', {"ok": True}) == {
        "json_valid": 1.0,
        "json_exact_match": 1.0,
    }
    assert score_json("not json", {}) == {
        "json_valid": 0.0,
        "json_exact_match": 0.0,
    }


def test_evaluation_dataset_loader_validates_cases_and_hashes_source(tmp_path):
    source = tmp_path / "cases.jsonl"
    source.write_text(
        json.dumps({
            "id": "text-1",
            "category": "instruction",
            "messages": [{"role": "user", "content": "Answer 42."}],
            "expected_text": "42",
        }) + "\n",
        encoding="utf-8",
    )
    dataset = load_evaluation_dataset(source)
    assert len(dataset.cases) == 1
    assert dataset.cases[0].case_id == "text-1"
    assert len(dataset.source_sha256) == 64


def test_evaluation_dataset_loader_rejects_duplicate_ids(tmp_path):
    source = tmp_path / "duplicates.jsonl"
    record = {
        "id": "same",
        "messages": [{"role": "user", "content": "x"}],
        "expected_text": "x",
    }
    source.write_text(
        json.dumps(record) + "\n" + json.dumps(record) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="repeats case ID"):
        load_evaluation_dataset(source)


def test_runner_writes_reproducible_report_for_text_json_and_tool_cases(tmp_path):
    cases_path = tmp_path / "cases.jsonl"
    tool_schema = [{
        "type": "function",
        "function": {
            "name": "lookup.value",
            "parameters": {"type": "object", "properties": {"key": {"type": "string"}}},
        },
    }]
    rows = [
        {
            "id": "text",
            "category": "instruction",
            "messages": [{"role": "user", "content": "What is the answer?"}],
            "expected_text": "The answer is 42.",
        },
        {
            "id": "json",
            "category": "structured",
            "messages": [{"role": "user", "content": "Return JSON."}],
            "expected_json": {"ok": True},
        },
        {
            "id": "tool",
            "category": "tool-use",
            "messages": [{"role": "user", "content": "Look up x."}],
            "tools": tool_schema,
            "expected_tool_calls": [{"name": "lookup.value", "arguments": {"key": "x"}}],
        },
    ]
    cases_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    dataset = load_evaluation_dataset(cases_path)

    class Generator:
        def __init__(self):
            self.responses = [
                {"role": "assistant", "content": "The answer is 42."},
                {"role": "assistant", "content": '{"ok": true}'},
                {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "lookup.value", "arguments": {"key": "x"}},
                }]},
            ]

        def generate(self, messages, tools, cancel_event):
            return self.responses.pop(0)

    result = run_evaluation(
        dataset,
        Generator(),
        tmp_path / "runs",
        model_label="test-model",
        config={"temperature": 0.0},
    )
    report = json.loads(Path(result["report_path"]).read_text(encoding="utf-8"))
    predictions = [
        json.loads(line)
        for line in Path(result["predictions_path"]).read_text(encoding="utf-8").splitlines()
    ]
    assert report["status"] == "completed"
    assert report["results"]["completed"] == 3
    assert report["results"]["aggregate"]["exact_match"] == 1.0
    assert report["results"]["aggregate"]["json_exact_match"] == 1.0
    assert report["results"]["aggregate"]["tool_call_exact_match"] == 1.0
    assert len(predictions) == 3
    assert report["dataset"]["source_sha256"] == dataset.source_sha256


def test_runner_records_generation_errors_and_cancellation(tmp_path):
    source = tmp_path / "cases.jsonl"
    source.write_text(
        json.dumps({
            "id": "case",
            "messages": [{"role": "user", "content": "x"}],
            "expected_text": "y",
        }) + "\n",
        encoding="utf-8",
    )
    dataset = load_evaluation_dataset(source)

    class BrokenGenerator:
        def generate(self, messages, tools, cancel_event):
            raise RuntimeError("server unavailable")

    failed = run_evaluation(dataset, BrokenGenerator(), tmp_path / "runs", model_label="broken")
    assert failed["report"]["status"] == "failed"
    assert failed["report"]["results"]["failed"] == 1

    import threading
    cancel = threading.Event()
    cancel.set()
    cancelled = run_evaluation(
        dataset,
        BrokenGenerator(),
        tmp_path / "runs",
        model_label="cancelled",
        cancel_event=cancel,
    )
    assert cancelled["report"]["status"] == "cancelled"
    assert cancelled["report"]["results"]["completed"] == 0


def test_tool_call_metrics_check_arguments_against_available_schema():
    from model_forge.evaluation.metrics import score_tool_calls
    from model_forge.tools.calls import ToolCall

    tools = [{
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }]
    valid = score_tool_calls(
        [ToolCall("call-1", "lookup", {"city": "London"})],
        [{"name": "lookup", "arguments": {"city": "London"}}],
        tools,
    )
    invalid = score_tool_calls(
        [ToolCall("call-2", "lookup", {"unexpected": "value"})],
        [{"name": "lookup", "arguments": {"unexpected": "value"}}],
        tools,
    )

    assert valid["tool_argument_schema_valid"] == 1.0
    assert invalid["tool_argument_schema_valid"] == 0.0
    assert invalid["tool_call_exact_match"] == 1.0
