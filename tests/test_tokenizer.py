import json

import pytest

from model_forge.datasets.importer import DatasetImportError
from model_forge.models.tokenizer import SPECIAL_TOKENS, iter_training_text, train_bpe_tokenizer


def test_tokenizer_text_iterator_reads_canonical_messages_and_tool_calls(tmp_path):
    source = tmp_path / "train.jsonl"
    source.write_text(json.dumps({"messages": [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "c1", "function": {"name": "lookup", "arguments": "{}"}}]},
        {"role": "tool", "content": "Result"},
    ]}) + "\n", encoding="utf-8")
    texts = list(iter_training_text(source))
    assert texts[0] == "<|user|> Hi"
    assert texts[1].startswith("<|tool_call|>")
    assert texts[2] == "<|tool|> Result"


def test_tokenizer_rejects_invalid_vocab_size(tmp_path):
    source = tmp_path / "train.jsonl"
    source.write_text(json.dumps({"messages": [{"role": "assistant", "content": "hello"}]}) + "\n")
    with pytest.raises(DatasetImportError, match="between 512"):
        train_bpe_tokenizer(source, tmp_path / "out", vocab_size=128)


def test_tokenizer_rejects_noncanonical_records(tmp_path):
    source = tmp_path / "train.jsonl"
    source.write_text(json.dumps({"unexpected": "record"}) + "\n")
    with pytest.raises(DatasetImportError, match="not canonical"):
        list(iter_training_text(source))


def test_required_special_tokens_are_unique():
    assert len(SPECIAL_TOKENS) == len(set(SPECIAL_TOKENS))
    assert "<|assistant|>" in SPECIAL_TOKENS


def test_train_tokenizer_and_prepare_disk_backed_token_stream(tmp_path):
    pytest.importorskip("tokenizers")
    from model_forge.models.token_stream import prepare_token_stream

    source = tmp_path / "train.jsonl"
    rows = [
        {"messages": [
            {"role": "user", "content": "What is a small transformer?"},
            {"role": "assistant", "content": "A compact neural language model."},
        ]}
        for _ in range(8)
    ]
    source.write_text(
        "".join(json.dumps(row) + chr(10) for row in rows), encoding="utf-8"
    )
    trained = train_bpe_tokenizer(source, tmp_path / "tokenizers", 512, 1)
    token_stream = prepare_token_stream(
        source, trained["output_dir"], tmp_path / "packed" / "train.bin"
    )
    metadata = json.loads(token_stream["metadata_path"].read_text(encoding="utf-8"))
    assert token_stream["token_count"] >= 2
    assert token_stream["token_stream"].stat().st_size == token_stream["token_count"] * 4
    assert metadata["tokenizer_sha256"] == json.loads(
        (trained["output_dir"] / "manifest.json").read_text(encoding="utf-8")
    )["tokenizer_sha256"]
    assert metadata["vocab_size"] == trained["vocab_size"]


def test_tokenizer_rejects_unknown_message_roles(tmp_path):
    source = tmp_path / "train.jsonl"
    source.write_text(json.dumps({
        "messages": [{"role": "root", "content": "not a supported role"}]
    }) + "\n", encoding="utf-8")
    with pytest.raises(DatasetImportError, match="unsupported message role"):
        list(iter_training_text(source))


def test_tokenizer_iterator_includes_tool_schemas(tmp_path):
    source = tmp_path / "tool-train.jsonl"
    tools = [{
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look up a value.",
            "parameters": {"type": "object", "properties": {"key": {"type": "string"}}},
        },
    }]
    source.write_text(json.dumps({
        "messages": [
            {"role": "user", "content": "Look up a value."},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call-1",
                "type": "function",
                "function": {"name": "lookup", "arguments": {"key": "x"}},
            }]},
            {"role": "tool", "tool_call_id": "call-1", "content": "Found."},
            {"role": "assistant", "content": "Found it."},
        ],
        "tools": tools,
    }) + "\n", encoding="utf-8")

    texts = list(iter_training_text(source))

    assert any(item.startswith("<|tool_call|>") for item in texts)
    assert any(item.startswith("<|tool_schema|>") and "lookup" in item for item in texts)
    assert "<|tool_schema|>" in SPECIAL_TOKENS
