"""Integration tests for TRL-compatible, arbitrary JSON tool-call dataset columns."""

import json

import pytest

datasets = pytest.importorskip("datasets")

from model_forge.finetuning.backend import _load_dataset


def test_tool_call_dataset_loads_mixed_argument_schemas_without_arrow_coercion(tmp_path):
    source = tmp_path / "tool-training.jsonl"
    rows = [
        {
            "messages": [
                {"role": "user", "content": "What is the weather in London?"},
                {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "weather-1",
                    "type": "function",
                    "function": {"name": "weather", "arguments": {"city": "London"}},
                }]},
                {"role": "tool", "tool_call_id": "weather-1", "name": "weather", "content": "Rain"},
                {"role": "assistant", "content": "It is raining."},
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }],
            "metadata": {"source": "weather-set"},
        },
        {
            "messages": [
                {"role": "user", "content": "Find a meeting."},
                {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "calendar-1",
                    "type": "function",
                    "function": {
                        "name": "calendar",
                        "arguments": {"date": "2026-12-20", "attendees": ["Ada", "Grace"]},
                    },
                }]},
                {"role": "tool", "tool_call_id": "calendar-1", "name": "calendar", "content": "Found."},
                {"role": "assistant", "content": "I found a meeting."},
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "calendar",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "date": {"type": "string"},
                            "attendees": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["date"],
                    },
                },
            }],
            "metadata": {"source": "calendar-set"},
        },
    ]
    source.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )

    dataset = _load_dataset(
        datasets.load_dataset,
        source,
        "Training",
        datasets_module=datasets,
    )

    assert len(dataset) == 2
    assert dataset.column_names == ["messages", "tools"]
    assert dataset[0]["messages"][1]["tool_calls"][0]["function"]["arguments"] == {
        "city": "London"
    }
    assert dataset[1]["messages"][1]["tool_calls"][0]["function"]["arguments"] == {
        "date": "2026-12-20",
        "attendees": ["Ada", "Grace"],
    }
    assert dataset[0]["tools"][0]["function"]["name"] == "weather"
    assert dataset[1]["tools"][0]["function"]["name"] == "calendar"
