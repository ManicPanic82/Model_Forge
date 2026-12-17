import json
import pytest

from model_forge.models.config import ModelConfig, forge_001_config


def test_forge_001_is_valid_and_near_ten_million_parameters():
    config = forge_001_config()
    assert config.validate() == []
    assert 9_000_000 < config.parameter_count() < 11_000_000
    assert config.head_dim == 64


def test_gqa_and_dimension_validation():
    config = ModelConfig(hidden_size=320, num_attention_heads=6, num_key_value_heads=4)
    errors = config.validate()
    assert any("divisible" in error for error in errors)


def test_parameter_estimate_accounts_for_untied_output_head():
    tied = ModelConfig()
    untied = ModelConfig(tie_word_embeddings=False)
    assert untied.parameter_count() - tied.parameter_count() == tied.vocab_size * tied.hidden_size


def test_resource_estimate_is_explicitly_static_and_dtype_aware():
    fp32 = ModelConfig(dtype="float32").resource_estimate()
    fp16 = ModelConfig(dtype="float16").resource_estimate()
    assert fp16["weights_bytes"] * 2 == fp32["weights_bytes"]
    assert fp32["full_training_static_bytes"] > fp32["weights_bytes"]


def test_config_save_and_load_round_trip(tmp_path):
    path = forge_001_config().save(tmp_path / "forge001.json")
    assert ModelConfig.load(path) == forge_001_config()


def test_invalid_config_cannot_be_saved(tmp_path):
    with pytest.raises(ValueError):
        ModelConfig(num_hidden_layers=0).save(tmp_path / "invalid.json")

def test_zero_attention_heads_returns_validation_error_not_exception():
    errors = ModelConfig(num_attention_heads=0).validate()
    assert any("head count" in error for error in errors)


def test_invalid_tokenizer_fingerprint_is_rejected():
    config = ModelConfig(tokenizer_sha256="not-a-sha")
    assert any("64-character hexadecimal" in error for error in config.validate())


def test_config_schema_version_and_unknown_fields_are_reported(tmp_path):
    path = tmp_path / "future.json"
    path.write_text(json.dumps({"schema_version": 99}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema version"):
        ModelConfig.load(path)

    path.write_text(json.dumps({"unexpected_option": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown fields"):
        ModelConfig.load(path)


def test_config_loads_legacy_unversioned_config(tmp_path):
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps({"vocab_size": 1024}), encoding="utf-8")
    assert ModelConfig.load(path).vocab_size == 1024
