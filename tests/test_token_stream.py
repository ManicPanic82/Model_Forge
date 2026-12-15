import hashlib
import json

import pytest

from model_forge.models.config import ModelConfig
from model_forge.models.token_stream import config_for_tokenizer, load_token_stream


def test_config_syncs_vocabulary_from_verified_manifest(tmp_path):
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text('{"version":"1.0"}', encoding="utf-8")
    digest = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "actual_vocab_size": 2048,
        "tokenizer_sha256": digest,
    }), encoding="utf-8")
    updated = config_for_tokenizer(ModelConfig(), manifest)
    assert updated.vocab_size == 2048
    assert updated.tokenizer_sha256 == digest
    assert ModelConfig().vocab_size == 8192


def test_config_sync_rejects_tampered_tokenizer(tmp_path):
    (tmp_path / "tokenizer.json").write_text("changed", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps({
        "actual_vocab_size": 2048,
        "tokenizer_sha256": "not-the-hash",
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        config_for_tokenizer(ModelConfig(), tmp_path / "manifest.json")


def test_load_token_stream_memory_maps_int32_data(tmp_path):
    torch = pytest.importorskip("torch")
    import array

    path = tmp_path / "train.bin"
    values = array.array("i", [1, 2, 3, 4])
    path.write_bytes(values.tobytes())
    path.with_suffix(".bin.json").write_text(json.dumps({
        "token_dtype": "int32",
        "token_count": 4,
    }), encoding="utf-8")
    result = load_token_stream(path)
    assert result.dtype == torch.int32
    assert result.tolist() == [1, 2, 3, 4]


def test_load_token_stream_rejects_inconsistent_metadata(tmp_path):
    path = tmp_path / "train.bin"
    path.write_bytes(b"1234")
    path.with_suffix(".bin.json").write_text(json.dumps({
        "token_dtype": "int32",
        "token_count": 99,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="file size"):
        load_token_stream(path)
