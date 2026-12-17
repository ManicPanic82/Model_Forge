import hashlib
import json

from model_forge.finetuning.config import FineTuningConfig
from model_forge.finetuning.manifest import (
    build_finetuning_manifest,
    fingerprint_local_model,
    save_finetuning_manifest,
    sha256_file,
)


def _model_directory(path):
    path.mkdir()
    (path / "config.json").write_text('{"model_type":"test"}', encoding="utf-8")
    (path / "tokenizer.json").write_text('{"version":"1"}', encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"fake-model-weights")
    return path


def test_local_model_fingerprint_tracks_config_tokenizer_and_weights(tmp_path):
    model = _model_directory(tmp_path / "base")
    first = fingerprint_local_model(model)
    (model / "model.safetensors").write_bytes(b"changed-model-weights")
    second = fingerprint_local_model(model)

    assert first["fingerprint_sha256"] != second["fingerprint_sha256"]
    assert {item["path"] for item in first["files"]} == {
        "config.json", "tokenizer.json", "model.safetensors",
    }


def test_finetuning_manifest_records_dataset_and_local_base_provenance(tmp_path):
    model = _model_directory(tmp_path / "base")
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    train.write_text('{"messages":[{"role":"assistant","content":"hello"}]}\n', encoding="utf-8")
    validation.write_text('{"messages":[{"role":"assistant","content":"world"}]}\n', encoding="utf-8")
    config = FineTuningConfig(
        base_model=str(model),
        train_dataset=train,
        validation_dataset=validation,
        output_dir=tmp_path / "run-001",
    )

    manifest = build_finetuning_manifest(
        config,
        package_versions={"transformers": "5.27.1", "trl": "1.20.0"},
        hardware={"gpu": "GTX 1660"},
    )
    destination = save_finetuning_manifest(manifest, tmp_path / "run-001" / "manifest.json")
    loaded = json.loads(destination.read_text(encoding="utf-8"))

    assert loaded["base_model"]["kind"] == "local"
    assert loaded["base_model"]["fingerprint"]["fingerprint_sha256"]
    assert loaded["datasets"]["train"]["sha256"] == hashlib.sha256(train.read_bytes()).hexdigest()
    assert loaded["datasets"]["validation"]["sha256"] == hashlib.sha256(validation.read_bytes()).hexdigest()
    assert loaded["hardware"]["gpu"] == "GTX 1660"


def test_hub_manifest_records_pinned_revision_without_downloading_model(tmp_path):
    train = tmp_path / "train.jsonl"
    train.write_text('{"messages":[{"role":"assistant","content":"hello"}]}\n', encoding="utf-8")
    config = FineTuningConfig(
        base_model="Qwen/Qwen3-0.6B",
        revision="b" * 40,
        train_dataset=train,
        output_dir=tmp_path / "hub-run",
    )

    manifest = build_finetuning_manifest(config, package_versions={})

    assert manifest["base_model"]["kind"] == "huggingface_hub"
    assert manifest["base_model"]["revision"] == "b" * 40
    assert manifest["base_model"]["fingerprint"] is None


def test_sha256_file_supports_cancellation(tmp_path):
    source = tmp_path / "large.bin"
    source.write_bytes(b"x" * (1024 * 1024 * 2))

    class Cancel:
        def is_set(self):
            return True

    try:
        sha256_file(source, cancel_event=Cancel())
    except InterruptedError as exc:
        assert "cancelled" in str(exc).lower()
    else:
        raise AssertionError("Expected the provenance scan to be cancelled.")



def test_manifest_progress_is_monotonic_across_dataset_and_model_hashes(tmp_path):
    model = _model_directory(tmp_path / "base")
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    train.write_text('{"messages":[{"role":"assistant","content":"hello"}]}\n', encoding="utf-8")
    validation.write_text('{"messages":[{"role":"assistant","content":"world"}]}\n', encoding="utf-8")
    config = FineTuningConfig(
        base_model=str(model),
        train_dataset=train,
        validation_dataset=validation,
        output_dir=tmp_path / "run",
    )
    updates = []

    build_finetuning_manifest(
        config,
        package_versions={},
        progress=lambda percent, message: updates.append(percent),
    )

    assert updates
    assert updates == sorted(updates)
    assert updates[-1] == 100
