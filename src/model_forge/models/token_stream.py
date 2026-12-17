"""Streaming tokenizer application and token-stream preparation helpers."""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from dataclasses import replace
from pathlib import Path
from typing import Any

from model_forge.models.config import ModelConfig


def load_tokenizer_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Load and verify a Model Forge tokenizer manifest against tokenizer.json."""
    manifest_file = Path(manifest_path).expanduser().resolve()
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Tokenizer manifest not found: {manifest_file}")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    tokenizer_file = manifest_file.parent / "tokenizer.json"
    if not tokenizer_file.is_file():
        raise FileNotFoundError(f"tokenizer.json is missing beside {manifest_file}")
    digest = hashlib.sha256(tokenizer_file.read_bytes()).hexdigest()
    if digest != manifest.get("tokenizer_sha256"):
        raise ValueError("Tokenizer SHA-256 does not match its manifest.")
    vocab_size = manifest.get("actual_vocab_size")
    if not isinstance(vocab_size, int) or vocab_size < 256:
        raise ValueError("Tokenizer manifest has an invalid actual_vocab_size.")
    return manifest


def config_for_tokenizer(config: ModelConfig, manifest_path: str | Path) -> ModelConfig:
    """Return a validated architecture config whose vocabulary matches a tokenizer."""
    manifest = load_tokenizer_manifest(manifest_path)
    updated = replace(
        config,
        vocab_size=manifest["actual_vocab_size"],
        tokenizer_sha256=manifest["tokenizer_sha256"],
    )
    errors = updated.validate()
    if errors:
        raise ValueError("Tokenizer/model configuration mismatch: " + "; ".join(errors))
    return updated


def prepare_token_stream(
    train_split: str | Path,
    tokenizer_dir: str | Path,
    output_path: str | Path,
    cancel_event: Any = None,
    progress: Any = None,
) -> dict[str, Any]:
    """Encode canonical JSONL into a disk-backed int32 stream without loading it all.

    Each message text is encoded independently with the tokenizer's EOS token
    appended, preserving message boundaries while keeping memory bounded.
    """
    import array
    if array.array("i").itemsize != 4:
        raise RuntimeError("This platform does not provide a 32-bit signed integer array type.")

    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise ImportError(
            "Preparing token streams requires the optional tokenizers extra. "
            'Install it with: python -m pip install -e ".[tokenizer]".'
        ) from exc

    from model_forge.models.tokenizer import iter_training_text

    source = Path(train_split).expanduser().resolve()
    tokenizer_root = Path(tokenizer_dir).expanduser().resolve()
    tokenizer_file = tokenizer_root / "tokenizer.json"
    manifest_file = tokenizer_root / "manifest.json"
    if not source.is_file():
        raise FileNotFoundError(f"Training split not found: {source}")
    if not tokenizer_file.is_file() or not manifest_file.is_file():
        raise FileNotFoundError("Choose a Model Forge tokenizer directory with tokenizer.json and manifest.json.")

    manifest = load_tokenizer_manifest(manifest_file)
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size != manifest["actual_vocab_size"]:
        raise ValueError("Tokenizer vocabulary size differs from its manifest.")
    eos_id = tokenizer.token_to_id("<|eos|>")
    bos_id = tokenizer.token_to_id("<|bos|>")
    if eos_id is None or bos_id is None:
        raise ValueError("Tokenizer must define <|bos|> and <|eos|> special tokens.")

    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    metadata_path = destination.with_suffix(destination.suffix + ".json")
    metadata_temporary = metadata_path.with_name(metadata_path.name + ".tmp")
    if destination.exists() or metadata_path.exists():
        raise FileExistsError(f"Token stream output already exists: {destination}")
    count = 0
    source_hash = hashlib.sha256()
    try:
        if progress is not None:
            progress(0, "Encoding training split to a disk-backed token stream")
        with source.open("rb") as source_handle:
            for chunk in iter(lambda: source_handle.read(1024 * 1024), b""):
                source_hash.update(chunk)
        with temporary.open("wb") as output:
            tokens = array.array("i", [bos_id])
            for index, text in enumerate(iter_training_text(source, cancel_event), 1):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Token stream preparation cancelled.")
                encoded = tokenizer.encode(text, add_special_tokens=False)
                if encoded.ids:
                    tokens.extend(encoded.ids)
                tokens.append(eos_id)
                if len(tokens) >= 65536:
                    output.write(tokens.tobytes())
                    count += len(tokens)
                    tokens = array.array("i")
                if progress is not None and index % 1000 == 0:
                    progress(0, f"Encoded {index:,} text segments, {count + len(tokens):,} tokens")
            if tokens:
                output.write(tokens.tobytes())
                count += len(tokens)
            output.flush()
        if count < 2:
            raise ValueError("Training split produced fewer than two tokens.")
        metadata = {
            "schema_version": 1,
            "token_stream": destination.name,
            "token_dtype": "int32",
            "byte_order": sys.byteorder,
            "token_count": count,
            "vocab_size": vocab_size,
            "tokenizer_sha256": manifest["tokenizer_sha256"],
            "dataset_sha256": source_hash.hexdigest(),
            "source_dataset": str(source),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with metadata_temporary.open("w", encoding="utf-8", newline="\n") as metadata_handle:
            json.dump(metadata, metadata_handle, indent=2)
            metadata_handle.flush()
        temporary.replace(destination)
        metadata_temporary.replace(metadata_path)
        if progress is not None:
            progress(100, f"Token stream ready: {count:,} tokens")
        return {
            "token_stream": destination,
            "metadata_path": metadata_path,
            "token_count": count,
            "vocab_size": vocab_size,
        }
    except Exception:
        temporary.unlink(missing_ok=True)
        metadata_temporary.unlink(missing_ok=True)
        if destination.exists() and not metadata_path.exists():
            destination.unlink(missing_ok=True)
        raise


def load_token_stream(token_stream: str | Path):
    """Open an int32 token stream as a disk-backed PyTorch tensor."""
    path = Path(token_stream).expanduser().resolve()
    metadata_path = path.with_suffix(path.suffix + ".json")
    if not path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("Token stream or its metadata sidecar is missing.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("token_dtype") != "int32":
        raise ValueError("Unsupported token stream dtype; expected int32.")
    if metadata.get("byte_order", sys.byteorder) != sys.byteorder:
        raise ValueError("Token stream byte order differs from this system.")
    count = metadata.get("token_count")
    if not isinstance(count, int) or count < 2:
        raise ValueError("Token stream metadata has an invalid token_count.")
    if path.stat().st_size != count * 4:
        raise ValueError("Token stream file size does not match its token_count.")
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            'Loading token streams requires the optional training extra: '
            'python -m pip install -e ".[training]".'
        ) from exc
    return torch.from_file(str(path), shared=False, size=count, dtype=torch.int32)
