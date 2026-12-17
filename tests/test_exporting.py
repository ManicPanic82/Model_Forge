from __future__ import annotations

import hashlib
import json

import pytest

from model_forge.exporting import create_checkpoint_bundle
from model_forge.models.config import ModelConfig


def _write_tokenizer(root):
    root.mkdir()
    tokenizer = root / "tokenizer.json"
    tokenizer.write_text('{"version":"1.0"}', encoding="utf-8")
    digest = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
    (root / "manifest.json").write_text(json.dumps({
        "tokenizer_sha256": digest,
        "actual_vocab_size": 512,
    }), encoding="utf-8")
    (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    return digest


def test_checkpoint_bundle_contains_verified_files_and_honest_model_card(tmp_path):
    tokenizer = tmp_path / "tokenizer"
    digest = _write_tokenizer(tokenizer)
    config = ModelConfig(
        vocab_size=512, tokenizer_sha256=digest,
    )
    config_path = tmp_path / "config.json"
    config.save(config_path)
    checkpoint = tmp_path / "latest_checkpoint.pt"
    checkpoint.write_bytes(b"trusted test checkpoint")
    output = tmp_path / "bundles"

    result = create_checkpoint_bundle(
        checkpoint, config_path, tokenizer, output,
        model_name="Forge test model", description="A small test model.",
    )
    bundle = tmp_path / "bundles" / "Forge-test-model-forge-checkpoint"
    manifest = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))

    assert result["status"] == "completed"
    assert (bundle / "checkpoint.pt").read_bytes() == checkpoint.read_bytes()
    assert manifest["format"] == "model-forge-native-checkpoint"
    assert manifest["tokenizer_sha256"] == digest
    assert manifest["source"]["absolute_paths_omitted_for_privacy"] is True
    assert str(tmp_path) not in json.dumps(manifest)
    model_card = (bundle / "README.md").read_text(encoding="utf-8")
    assert "can be loaded by the Model Forge native" in model_card
    assert "not a self-contained executable" in model_card
    assert "Hugging Face Transformers model export" in model_card
    assert hashlib.sha256((bundle / "checkpoint.pt").read_bytes()).hexdigest() == manifest["files"]["checkpoint.pt"]["sha256"]
    assert "README.md" in manifest["files"]
    assert hashlib.sha256((bundle / "README.md").read_bytes()).hexdigest() == manifest["files"]["README.md"]["sha256"]


def test_checkpoint_bundle_rejects_mismatched_tokenizer_and_existing_destination(tmp_path):
    tokenizer = tmp_path / "tokenizer"
    digest = _write_tokenizer(tokenizer)
    config_path = tmp_path / "config.json"
    ModelConfig(vocab_size=512, tokenizer_sha256="0" * 64).save(config_path)
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")

    with pytest.raises(ValueError, match="not bound"):
        create_checkpoint_bundle(checkpoint, config_path, tokenizer, tmp_path / "out", model_name="Forge")

    ModelConfig(vocab_size=512, tokenizer_sha256=digest).save(config_path)
    output = tmp_path / "out"
    output.mkdir()
    (output / "Forge-forge-checkpoint").mkdir()
    with pytest.raises(FileExistsError):
        create_checkpoint_bundle(checkpoint, config_path, tokenizer, output, model_name="Forge")


def test_checkpoint_bundle_cancellation_leaves_no_partial_output(tmp_path):
    import threading

    tokenizer = tmp_path / "tokenizer"
    digest = _write_tokenizer(tokenizer)
    config_path = tmp_path / "config.json"
    ModelConfig(vocab_size=512, tokenizer_sha256=digest).save(config_path)
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    cancel = threading.Event()
    cancel.set()

    with pytest.raises(InterruptedError):
        create_checkpoint_bundle(checkpoint, config_path, tokenizer, tmp_path / "out", model_name="Forge", cancel_event=cancel)
    assert list((tmp_path / "out").glob("Forge-forge-checkpoint")) == [] if (tmp_path / "out").exists() else True


def test_checkpoint_bundle_cancels_during_hashing_and_cleans_temporary_files(tmp_path):
    import threading

    tokenizer = tmp_path / "tokenizer"
    digest = _write_tokenizer(tokenizer)
    config_path = tmp_path / "config.json"
    ModelConfig(vocab_size=512, tokenizer_sha256=digest).save(config_path)
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    output = tmp_path / "out"
    cancel = threading.Event()

    def progress(percent, _message):
        if percent == 70:
            cancel.set()

    with pytest.raises(InterruptedError):
        create_checkpoint_bundle(
            checkpoint, config_path, tokenizer, output,
            model_name="Forge", cancel_event=cancel, progress=progress,
        )
    assert not (output / "Forge-forge-checkpoint").exists()
    assert list(output.iterdir()) == []
