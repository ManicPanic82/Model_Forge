"""Portable, provenance-preserving Model Forge checkpoint bundles.

This format packages a resumable native training checkpoint for the Model Forge
native inference runtime. It is not a self-contained executable or Transformers export.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from model_forge.models.config import ModelConfig
from model_forge.models.token_stream import load_tokenizer_manifest


def _check_cancel(cancel_event: Any) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Checkpoint bundle export cancelled.")


def _sha256(path: Path, cancel_event: Any = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            _check_cancel(cancel_event)
            digest.update(chunk)
    return digest.hexdigest()


def _copy_file(source: Path, destination: Path, cancel_event: Any = None) -> None:
    with source.open("rb") as source_handle, destination.open("wb") as destination_handle:
        while chunk := source_handle.read(1024 * 1024):
            _check_cancel(cancel_event)
            destination_handle.write(chunk)
    shutil.copystat(source, destination)


def create_checkpoint_bundle(
    checkpoint_path: str | Path,
    config_path: str | Path,
    tokenizer_dir: str | Path,
    output_root: str | Path,
    *,
    model_name: str,
    description: str = "",
    cancel_event: Any = None,
    progress: Any = None,
) -> dict[str, Any]:
    """Create an atomic bundle containing a checkpoint, config and verified tokenizer."""
    if not isinstance(model_name, str) or not model_name.strip() or len(model_name) > 128:
        raise ValueError("Model name must contain 1 to 128 characters.")
    if not isinstance(description, str) or len(description) > 4000:
        raise ValueError("Description must be at most 4000 characters.")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", model_name.strip()).strip(".-_")
    if not slug:
        raise ValueError("Model name must contain letters or numbers.")

    checkpoint = Path(checkpoint_path).expanduser().resolve(strict=True)
    config_file = Path(config_path).expanduser().resolve(strict=True)
    tokenizer_root = Path(tokenizer_dir).expanduser().resolve(strict=True)
    if not checkpoint.is_file() or checkpoint.suffix.lower() not in {".pt", ".pth"}:
        raise ValueError("Choose a Model Forge .pt or .pth training checkpoint.")
    if not config_file.is_file():
        raise ValueError("Model configuration must be an existing JSON file.")
    if not tokenizer_root.is_dir():
        raise ValueError("Choose a tokenizer directory.")
    config = ModelConfig.load(config_file)
    errors = config.validate()
    if errors:
        raise ValueError("Invalid model configuration: " + "; ".join(errors))
    tokenizer_manifest = load_tokenizer_manifest(tokenizer_root / "manifest.json")
    if config.vocab_size != tokenizer_manifest["actual_vocab_size"]:
        raise ValueError("Model vocabulary does not match the selected tokenizer.")
    if config.tokenizer_sha256 != tokenizer_manifest["tokenizer_sha256"]:
        raise ValueError("Model configuration is not bound to the selected tokenizer.")

    required = ["tokenizer.json", "manifest.json"]
    optional = ["tokenizer_config.json", "special_tokens_map.json"]
    tokenizer_files = [tokenizer_root / name for name in required]
    tokenizer_files.extend(tokenizer_root / name for name in optional if (tokenizer_root / name).is_file())
    if any(not path.is_file() for path in tokenizer_files):
        raise FileNotFoundError("Tokenizer bundle is missing tokenizer.json or manifest.json.")

    root = Path(output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    destination = root / f"{slug}-forge-checkpoint"
    if destination.exists():
        raise FileExistsError(f"Bundle destination already exists: {destination}")
    temporary = Path(tempfile.mkdtemp(prefix=f".{slug}-", dir=root))
    try:
        _check_cancel(cancel_event)
        _copy_file(checkpoint, temporary / "checkpoint.pt", cancel_event)
        _copy_file(config_file, temporary / "config.json", cancel_event)
        tokenizer_target = temporary / "tokenizer"
        tokenizer_target.mkdir()
        for source in tokenizer_files:
            _copy_file(source, tokenizer_target / source.name, cancel_event)
        if progress is not None:
            progress(70, "Writing bundle provenance and model card...")
        model_card = (
            f"# {model_name.strip()}\n\n"
            f"{description.strip()}\n\n"
            "## Artifact type\n\n"
            "This is a Model Forge native training checkpoint bundle. It contains "
            "the resumable training checkpoint, validated architecture configuration, "
            "and the exact tokenizer files. It can be loaded by the Model Forge native "
            "inference runtime, but it is not a self-contained executable or a "
            "Hugging Face Transformers model export.\n\n"
            "## Architecture\n\n"
            f"- Architecture: `{config.architecture}`\n"
            f"- Parameters: {config.parameter_count():,}\n"
            f"- Vocabulary: {config.vocab_size:,}\n"
            f"- Context: {config.max_position_embeddings:,}\n"
            f"- Tokenizer SHA-256: `{tokenizer_manifest['tokenizer_sha256']}`\n\n"
            "## Provenance\n\n"
            "See `bundle.json` for source paths, file hashes, sizes and creation time. "
            "Review the original dataset and model licenses separately before redistribution.\n"
        )
        (temporary / "README.md").write_text(model_card, encoding="utf-8")
        files = sorted(
            path for path in temporary.rglob("*") if path.is_file()
        )
        manifest = {
            "schema_version": 1,
            "format": "model-forge-native-checkpoint",
            "model_name": model_name.strip(),
            "description": description.strip(),
            "created_at": datetime.now(UTC).isoformat(),
            "architecture": config.architecture,
            "parameter_count": config.parameter_count(),
            "model_config": config_file.name,
            "tokenizer_sha256": tokenizer_manifest["tokenizer_sha256"],
            "source": {
                "checkpoint_filename": checkpoint.name,
                "config_filename": config_file.name,
                "tokenizer_directory_name": tokenizer_root.name,
                "absolute_paths_omitted_for_privacy": True,
            },
            "files": {
                path.relative_to(temporary).as_posix(): {
                    "sha256": _sha256(path, cancel_event),
                    "size_bytes": path.stat().st_size,
                }
                for path in files
            },
            "limitations": [
                "Requires the Model Forge native inference runtime; not a self-contained executable.",
                "Not a Hugging Face Transformers export.",
                "GGUF and Ollama conversion are not included.",
            ],
        }
        (temporary / "bundle.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        _check_cancel(cancel_event)
        temporary.rename(destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    result = {
        "status": "completed",
        "bundle_path": str(destination),
        "manifest_path": str(destination / "bundle.json"),
        "format": "model-forge-native-checkpoint",
        "files": len(manifest["files"]) + 1,
    }
    if progress is not None:
        progress(100, "Checkpoint bundle created.")
    return result
