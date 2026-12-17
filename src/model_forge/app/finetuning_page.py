import json
import pytest
from model_forge.datasets.importer import DatasetImportError
from model_forge.datasets.transforms import find_prepared_dataset, normalise_record, prepare_dataset

def test_normalise_instruction_and_metadata():
    result = normalise_record({"instruction":"Add","input":"2+2","output":"4","source":"unit"})
    assert result["messages"] == [{"role":"user","content":"Add\n\n2+2"},{"role":"assistant","content":"4"}]
    assert result["metadata"] == {"source":"unit"}

def test_preserve_tool_call_messages():
    calls = [{"id":"call_1","type":"function","function":{"name":"weather","arguments":"{}"}}]
    result = normalise_record({"messages":[{"role":"user","content":"Weather?"},
        {"role":"assistant","content":None,"tool_calls":calls},
        {"role":"tool","tool_call_id":"call_1","content":"Sunny"},
        {"role":"assistant","content":"It is sunny."}]})
    assert result["messages"][1]["tool_calls"] == calls

def test_deduplicate_and_split_reproducibly(tmp_path):
    source = tmp_path / "source.jsonl"
    rows = [{"instruction":f"Question {i}","output":f"Answer {i}"} for i in range(100)]
    rows.append({**rows[0], "source": "alternate-metadata"})
    source.write_text("\n".join(json.dumps(row) for row in rows)+"\n", encoding="utf-8")
    first = prepare_dataset(source, tmp_path / "prepared", seed=77)
    second = prepare_dataset(source, tmp_path / "prepared", seed=77)
    assert first["duplicates_removed"] == 1
    assert sum(first["counts"][key] for key in ("train","validation","test")) == 100
    assert first["counts"] == second["counts"]
    for split in ("train","validation","test"):
        assert first["split_paths"][split].read_bytes() == second["split_paths"][split].read_bytes()

def test_invalid_rows_are_reported(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({"text":"hello"})+"\n"+json.dumps({"bad":"shape"})+"\n", encoding="utf-8")
    result = prepare_dataset(source, tmp_path / "prepared")
    assert result["counts"]["invalid"] == 1
    invalid = json.loads((result["output_dir"] / "invalid.jsonl").read_text(encoding="utf-8"))
    assert "unrecognised record" in invalid["error"]

def test_bad_ratios_rejected(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({"text":"hello"})+"\n", encoding="utf-8")
    with pytest.raises(DatasetImportError, match="sum to 1"):
        prepare_dataset(source, tmp_path / "prepared", 0.8, 0.3, -0.1)


def test_deduplication_can_be_disabled(tmp_path):
    source = tmp_path / "source.jsonl"
    row = {"text": "same document"}
    source.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    result = prepare_dataset(source, tmp_path / "prepared", deduplicate=False)
    assert result["duplicates_removed"] == 0
    assert sum(result["counts"][key] for key in ("train", "validation", "test")) == 2
    manifest = json.loads((result["output_dir"] / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["deduplication"]["enabled"] is False


def test_blank_text_rows_are_skipped_as_corpus_separators(tmp_path):
    source = tmp_path / "wikitext-like.jsonl"
    rows = [
        {"text": "First article."},
        {"text": ""},
        {"text": "   "},
        {"text": "Second article."},
    ]
    source.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    result = prepare_dataset(source, tmp_path / "prepared", deduplicate=False)
    assert result["counts"]["invalid"] == 0
    assert sum(result["counts"][key] for key in ("train", "validation", "test")) == 2
    manifest = json.loads((result["output_dir"] / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_records"] == 4
    assert manifest["unique_valid_records"] == 2



def test_find_prepared_dataset_reuses_only_exact_source_and_settings(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text(
        "\n".join(json.dumps({"text": f"record {i}"}) for i in range(30)) + "\n",
        encoding="utf-8",
    )
    output_root = tmp_path / "prepared"
    first = prepare_dataset(source, output_root, seed=42, deduplicate=True)

    reused = find_prepared_dataset(source, output_root, seed=42, deduplicate=True)
    assert reused is not None
    assert reused["reused"] is True
    assert reused["output_dir"] == first["output_dir"]
    assert reused["split_paths"] == first["split_paths"]
    assert reused["counts"] == first["counts"]

    assert find_prepared_dataset(source, output_root, seed=43, deduplicate=True) is None
    assert find_prepared_dataset(source, output_root, seed=42, deduplicate=False) is None

    source.write_text(source.read_text(encoding="utf-8") + json.dumps({"text": "new record"}) + "\n", encoding="utf-8")
    assert find_prepared_dataset(source, output_root, seed=42, deduplicate=True) is None


def test_tool_schemas_are_preserved_and_included_in_deduplication(tmp_path):
    source = tmp_path / "tool-data.jsonl"
    messages = [
        {"role": "user", "content": "Look up the weather."},
        {"role": "assistant", "content": "I will check."},
    ]
    tool_a = [{"type": "function", "function": {
        "name": "weather", "parameters": {"type": "object", "properties": {}}
    }}]
    tool_b = [{"type": "function", "function": {
        "name": "calendar", "parameters": {"type": "object", "properties": {}}
    }}]
    rows = [
        {"messages": messages, "tools": tool_a, "source": "first"},
        {"messages": messages, "tools": tool_b, "source": "second"},
        {"messages": messages, "tools": tool_a, "source": "alternate metadata"},
    ]
    source.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    result = prepare_dataset(source, tmp_path / "prepared")
    assert result["duplicates_removed"] == 1
    records = [
        json.loads(line)
        for split in ("train", "validation", "test")
        for line in result["split_paths"][split].read_text(encoding="utf-8").splitlines()
    ]
    assert {record["tools"][0]["function"]["name"] for record in records} == {
        "weather", "calendar"
    }
    assert all("tools" not in record.get("metadata", {}) for record in records)


def test_normalise_preserves_tool_schemas_as_training_data():
    definitions = [{
        "type": "function",
        "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}},
    }]
    result = normalise_record({
        "messages": [{"role": "assistant", "content": "I can look that up."}],
        "tools": definitions,
        "source": "test",
    })
    assert result["tools"] == definitions
    assert result["metadata"] == {"source": "test"}
