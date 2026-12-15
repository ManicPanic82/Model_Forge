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
