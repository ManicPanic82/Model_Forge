from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from model_forge.core.registry import ArtifactRegistry, RegistryError, hash_artifact


def test_hash_artifact_is_deterministic_for_files_and_directories(tmp_path):
    file_path = tmp_path / "weights.bin"
    file_path.write_bytes(b"model-weights")
    first = hash_artifact(file_path)
    assert first == hashlib.sha256(b"model-weights").hexdigest()
    assert first == hash_artifact(file_path)

    directory = tmp_path / "model"
    directory.mkdir()
    (directory / "config.json").write_text('{"hidden_size":32}', encoding="utf-8")
    (directory / "weights.bin").write_bytes(b"weights")
    digest = hash_artifact(directory)
    assert len(digest) == 64
    assert digest == hash_artifact(directory)
    (directory / "weights.bin").write_bytes(b"changed")
    assert digest != hash_artifact(directory)


def test_registry_registers_artifacts_and_returns_lineage(tmp_path):
    database = tmp_path / "registry.sqlite3"
    base_path = tmp_path / "base"
    base_path.mkdir()
    (base_path / "config.json").write_text("{}", encoding="utf-8")
    adapter_path = tmp_path / "adapter"
    adapter_path.mkdir()
    (adapter_path / "adapter_config.json").write_text("{}", encoding="utf-8")

    registry = ArtifactRegistry(database)
    base = registry.register_artifact(
        "Base model", "base_model", base_path, metadata={"revision": "abc123"}
    )
    adapter = registry.register_artifact(
        "SFT adapter",
        "adapter",
        adapter_path,
        parent_id=base.artifact_id,
        metadata={"method": "lora"},
    )

    assert registry.get_artifact(adapter.artifact_id) == adapter
    assert [item.artifact_id for item in registry.get_lineage(adapter.artifact_id)] == [
        adapter.artifact_id,
        base.artifact_id,
    ]
    assert registry.list_artifacts(artifact_type="adapter")[0] == adapter


def test_registry_rejects_unknown_parent_and_unsupported_artifact_type(tmp_path):
    path = tmp_path / "artifact"
    path.write_text("x", encoding="utf-8")
    registry = ArtifactRegistry(tmp_path / "registry.sqlite3")

    with pytest.raises(RegistryError, match="FOREIGN KEY"):
        registry.register_artifact("Adapter", "adapter", path, parent_id="missing")
    with pytest.raises(ValueError, match="Unsupported artifact type"):
        registry.register_artifact("Unknown", "unknown", path)


def test_registry_registers_only_completed_evaluation_reports(tmp_path):
    artifact_path = tmp_path / "model"
    artifact_path.write_text("weights", encoding="utf-8")
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps({
        "schema_version": 1,
        "status": "completed",
        "dataset": {"source_sha256": "a" * 64},
        "results": {"aggregate": {"exact_match": 0.9}},
    }), encoding="utf-8")

    registry = ArtifactRegistry(tmp_path / "registry.sqlite3")
    artifact = registry.register_artifact("Model", "base_model", artifact_path)
    evaluation = registry.register_evaluation(report_path, artifact_id=artifact.artifact_id)

    assert evaluation.artifact_id == artifact.artifact_id
    assert evaluation.dataset_sha256 == "a" * 64
    assert evaluation.metrics == {"exact_match": 0.9}
    assert registry.list_evaluations(artifact_id=artifact.artifact_id) == [evaluation]

    report_path.write_text(json.dumps({
        "schema_version": 1,
        "status": "cancelled",
        "dataset": {},
        "results": {},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="Only completed"):
        registry.register_evaluation(report_path)


def test_registry_rejects_symlinks_inside_artifact_directory(tmp_path):
    target = tmp_path / "outside.bin"
    target.write_bytes(b"secret")
    directory = tmp_path / "artifact"
    directory.mkdir()
    link = directory / "linked.bin"
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is not available on this runner.")
    with pytest.raises(RegistryError, match="symbolic link"):
        hash_artifact(directory)
