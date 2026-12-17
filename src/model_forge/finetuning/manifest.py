"""Reproducibility manifests for pretrained-model fine-tuning runs."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable


_PROGRESS = Callable[[int, str], None]


def sha256_file(
    path: str | Path,
    *,
    cancel_event: Any = None,
    progress: _PROGRESS | None = None,
    progress_start: int = 0,
    progress_span: int = 100,
    label: str | None = None,
) -> str:
    """Hash a file in bounded memory and support cancellation between chunks."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    digest = hashlib.sha256()
    size = max(source.stat().st_size, 1)
    processed = 0
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Fine-tuning provenance scan cancelled.")
            digest.update(chunk)
            processed += len(chunk)
            if progress is not None:
                percent = progress_start + int(progress_span * min(processed / size, 1.0))
                progress(percent, f"Hashing {label or source.name}")
    if progress is not None and source.stat().st_size == 0:
        progress(progress_start + progress_span, f"Hashing {label or source.name}")
    return digest.hexdigest()


def fingerprint_local_model(
    model_dir: str | Path,
    *,
    cancel_event: Any = None,
    progress: _PROGRESS | None = None,
    progress_start: int = 0,
    progress_span: int = 100,
) -> dict[str, Any]:
    """Create a content fingerprint from HF config, tokenizer and weight files."""
    root = Path(model_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Local base-model directory does not exist: {root}")

    metadata_names = {
        "config.json", "generation_config.json", "tokenizer.json",
        "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
        "vocab.json", "merges.txt", "tokenizer.model",
    }
    metadata_files = [
        path for path in root.iterdir()
        if path.is_file() and path.name in metadata_names
    ]
    weight_files = sorted(
        path for pattern in ("*.safetensors", "pytorch_model*.bin", "*.pt", "*.pth")
        for path in root.rglob(pattern)
        if path.is_file()
    )
    files = sorted(set(metadata_files + weight_files))
    if not any(path.name == "config.json" for path in metadata_files):
        raise ValueError("Local base model is missing config.json.")
    if not weight_files:
        raise ValueError("Local base model has no supported weight files.")

    total_bytes = sum(path.stat().st_size for path in files) or 1
    overall = hashlib.sha256()
    records: list[dict[str, Any]] = []
    completed_bytes = 0
    for path in files:
        relative = path.relative_to(root).as_posix()
        file_start = progress_start + int(progress_span * completed_bytes / total_bytes)
        file_end = progress_start + int(
            progress_span * (completed_bytes + path.stat().st_size) / total_bytes
        )
        file_span = max(0, file_end - file_start)
        file_digest = sha256_file(
            path,
            cancel_event=cancel_event,
            progress=progress,
            progress_start=file_start,
            progress_span=file_span,
            label=relative,
        )
        size = path.stat().st_size
        record = {"path": relative, "size_bytes": size, "sha256": file_digest}
        records.append(record)
        overall.update(relative.encode("utf-8"))
        overall.update(b"\0")
        overall.update(str(size).encode("ascii"))
        overall.update(b"\0")
        overall.update(file_digest.encode("ascii"))
        completed_bytes += size
        if progress is not None:
            progress(
                progress_start + int(progress_span * completed_bytes / total_bytes),
                f"Fingerprinted {relative}",
            )

    return {
        "path": str(root),
        "fingerprint_sha256": overall.hexdigest(),
        "files": records,
    }


def build_finetuning_manifest(
    config: Any,
    *,
    package_versions: dict[str, str | None],
    hardware: dict[str, Any] | None = None,
    cancel_event: Any = None,
    progress: _PROGRESS | None = None,
) -> dict[str, Any]:
    """Build a run manifest with base-model and dataset provenance."""
    errors = config.validate()
    if errors:
        raise ValueError("; ".join(errors))

    cursor = 0
    if progress is not None:
        progress(0, "Hashing training dataset")
    train_hash = sha256_file(
        config.train_dataset,
        cancel_event=cancel_event,
        progress=progress,
        progress_start=cursor,
        progress_span=25,
        label="training dataset",
    )
    cursor = 25
    validation = None
    if config.validation_dataset is not None:
        validation_hash = sha256_file(
            config.validation_dataset,
            cancel_event=cancel_event,
            progress=progress,
            progress_start=cursor,
            progress_span=15,
            label="validation dataset",
        )
        validation = {
            "path": str(Path(config.validation_dataset).expanduser().resolve()),
            "sha256": validation_hash,
        }
        cursor += 15

    source_manifest = None
    if config.dataset_manifest_path is not None:
        source_manifest_hash = sha256_file(
            config.dataset_manifest_path,
            cancel_event=cancel_event,
            progress=progress,
            progress_start=cursor,
            progress_span=10,
            label="prepared dataset manifest",
        )
        source_manifest = {
            "path": str(Path(config.dataset_manifest_path).expanduser().resolve()),
            "sha256": source_manifest_hash,
        }
        cursor += 10

    base_path = Path(config.base_model).expanduser()
    if base_path.is_dir():
        base_model = {
            "identifier": str(base_path.resolve()),
            "kind": "local",
            "revision": None,
            "fingerprint": fingerprint_local_model(
                base_path,
                cancel_event=cancel_event,
                progress=progress,
                progress_start=cursor,
                progress_span=100 - cursor,
            ),
        }
    else:
        base_model = {
            "identifier": config.base_model,
            "kind": "huggingface_hub",
            "revision": config.revision,
            "fingerprint": None,
        }
        if progress is not None:
            progress(100, "Fine-tuning provenance complete")
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Fine-tuning provenance scan cancelled.")

    return {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "run_id": Path(config.output_dir).name,
        "base_model": base_model,
        "datasets": {
            "train": {
                "path": str(Path(config.train_dataset).expanduser().resolve()),
                "sha256": train_hash,
            },
            "validation": validation,
            "source_manifest": source_manifest,
        },
        "training": config.to_dict(),
        "environment": dict(package_versions),
        "hardware": dict(hardware or {}),
    }


def save_finetuning_manifest(manifest: dict[str, Any], path: str | Path) -> Path:
    """Atomically write a fine-tuning manifest."""
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return destination
