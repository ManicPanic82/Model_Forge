"""Optional byte-level BPE tokenizer training for canonical Model Forge datasets."""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator

from model_forge.datasets.importer import DatasetImportError, safe_dataset_component

ALLOWED_ROLES = {"system", "developer", "user", "assistant", "tool"}

SPECIAL_TOKENS = [
    "<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>",
    "<|system|>", "<|developer|>", "<|user|>", "<|assistant|>", "<|tool|>",
    "<|tool_call|>", "<|tool_result|>", "<|tool_schema|>",
]


def iter_training_text(source: str | Path, cancel_event: Any = None) -> Iterator[str]:
    path = Path(source).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() not in {".jsonl", ".ndjson"}:
        raise DatasetImportError("Tokenizer training requires a JSONL or NDJSON training split.")
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Tokenizer training cancelled.")
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetImportError(f"Invalid JSON on tokenizer input line {line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise DatasetImportError(f"Tokenizer input line {line_number} must be an object.")
            messages = record.get("messages")
            if isinstance(messages, list):
                for message in messages:
                    if not isinstance(message, dict):
                        continue
                    role = str(message.get("role", "assistant")).strip().lower()
                    if role not in ALLOWED_ROLES:
                        raise DatasetImportError(
                            f"Tokenizer input line {line_number} has unsupported message role: {role!r}."
                        )
                    content = message.get("content")
                    if isinstance(content, str) and content.strip():
                        yield f"<|{role}|> {content}"
                    elif isinstance(content, list):
                        parts = []
                        for part in content:
                            if isinstance(part, dict) and isinstance(part.get("text"), str):
                                parts.append(part["text"])
                        if parts:
                            yield f"<|{role}|> {' '.join(parts)}"
                    tool_calls = message.get("tool_calls")
                    if tool_calls:
                        yield f"<|tool_call|> {json.dumps(tool_calls, ensure_ascii=False, sort_keys=True)}"
                raw_tools = record.get("tools")
                if raw_tools is not None:
                    if isinstance(raw_tools, str):
                        try:
                            raw_tools = json.loads(raw_tools)
                        except json.JSONDecodeError as exc:
                            raise DatasetImportError(
                                f"Tokenizer input line {line_number} has invalid tools JSON: {exc}"
                            ) from exc
                    if not isinstance(raw_tools, list):
                        raise DatasetImportError(
                            f"Tokenizer input line {line_number} tools must be a list."
                        )
                    if raw_tools:
                        yield f"<|tool_schema|> {json.dumps(raw_tools, ensure_ascii=False, sort_keys=True)}"
            elif isinstance(record.get("text"), str):
                yield record["text"]
            else:
                raise DatasetImportError(
                    f"Tokenizer input line {line_number} is not canonical conversational JSONL."
                )


def train_bpe_tokenizer(
    source: str | Path,
    output_root: str | Path,
    vocab_size: int = 8192,
    min_frequency: int = 2,
    cancel_event: Any = None,
    progress: Any = None,
) -> dict[str, Any]:
    """Train a byte-level BPE tokenizer and save reproducibility metadata."""
    if vocab_size < 512 or vocab_size > 262144:
        raise DatasetImportError("Tokenizer vocabulary must be between 512 and 262144.")
    if min_frequency < 1:
        raise DatasetImportError("Minimum token frequency must be at least 1.")
    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    except ImportError as exc:
        raise DatasetImportError(
            "Tokenizer training requires the optional tokenizers extra. Install model-forge[tokenizer]."
        ) from exc

    source_path = Path(source).expanduser().resolve()
    source_hash = hashlib.sha256()
    with source_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            source_hash.update(chunk)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output_id = f"{safe_dataset_component(source_path.stem)}-tokenizer-{stamp}"
    destination = Path(output_root).expanduser().resolve() / output_id
    destination.mkdir(parents=True, exist_ok=False)
    try:
        if progress is not None:
            progress(5, "Training byte-level BPE tokenizer")
        tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tokenizer.train_from_iterator(
            iter_training_text(source_path, cancel_event),
            trainer=trainer,
        )
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Tokenizer training cancelled.")
        actual_vocab_size = tokenizer.get_vocab_size()
        special_ids = {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS}
        if any(token_id is None for token_id in special_ids.values()):
            raise RuntimeError("Tokenizer training did not preserve every required special token.")
        tokenizer_path = destination / "tokenizer.json"
        tokenizer.save(str(tokenizer_path))
        special_map = {
            "pad_token": "<|pad|>", "unk_token": "<|unk|>",
            "bos_token": "<|bos|>", "eos_token": "<|eos|>",
            "additional_special_tokens": SPECIAL_TOKENS[4:],
        }
        (destination / "special_tokens_map.json").write_text(
            json.dumps(special_map, indent=2), encoding="utf-8"
        )
        tokenizer_config = {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "model_max_length": 2048,
            "clean_up_tokenization_spaces": False,
            **special_map,
        }
        (destination / "tokenizer_config.json").write_text(
            json.dumps(tokenizer_config, indent=2), encoding="utf-8"
        )
        tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
        manifest = {
            "schema_version": 1,
            "dataset": str(source_path),
            "dataset_sha256": source_hash.hexdigest(),
            "created_at": datetime.now(UTC).isoformat(),
            "algorithm": "byte_level_bpe",
            "requested_vocab_size": vocab_size,
            "actual_vocab_size": actual_vocab_size,
            "min_frequency": min_frequency,
            "special_tokens": special_ids,
            "tokenizer_sha256": tokenizer_hash,
        }
        manifest_path = destination / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if progress is not None:
            progress(100, f"Tokenizer ready: {actual_vocab_size:,} tokens")
        return {
            "tokenizer_path": tokenizer_path,
            "manifest_path": manifest_path,
            "output_dir": destination,
            "vocab_size": actual_vocab_size,
            "special_tokens": special_ids,
        }
    except Exception:
        for path in destination.iterdir():
            path.unlink(missing_ok=True)
        try:
            destination.rmdir()
        except OSError:
            pass
        raise
