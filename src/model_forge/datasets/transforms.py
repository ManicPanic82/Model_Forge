"""Deterministic dataset normalisation, deduplication and split preparation."""
from __future__ import annotations
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from model_forge.datasets.importer import DatasetImportError, safe_dataset_component

_ALLOWED_ROLES = {"system", "developer", "user", "assistant", "tool"}

def normalise_record(record: dict[str, Any]) -> dict[str, Any]:
    """Map common text, instruction and chat records to canonical messages."""
    raw_messages = record.get("messages", record.get("conversation", record.get("chat")))
    if raw_messages is not None:
        if not isinstance(raw_messages, list) or not raw_messages:
            raise ValueError("messages must be a non-empty list")
        messages = []
        for index, message in enumerate(raw_messages):
            if not isinstance(message, dict):
                raise ValueError(f"message {index} must be an object")
            role = str(message.get("role", "")).strip().lower()
            if role not in _ALLOWED_ROLES:
                raise ValueError(f"message {index} has unsupported role {role!r}")
            if "content" not in message and not message.get("tool_calls"):
                raise ValueError(f"message {index} needs content or tool_calls")
            item = dict(message)
            item["role"] = role
            if item.get("content") is not None and not isinstance(item["content"], (str, list)):
                raise ValueError(f"message {index} content must be text, a content-part list or null")
            messages.append(item)
        if not any(message["role"] == "assistant" for message in messages):
            raise ValueError("conversation must contain an assistant message")
    elif "prompt" in record and "response" in record:
        messages = [{"role": "user", "content": str(record["prompt"])},
                    {"role": "assistant", "content": str(record["response"])}]
    elif "instruction" in record and ("output" in record or "response" in record):
        prompt = str(record["instruction"])
        if record.get("input") not in (None, ""):
            prompt = f"{prompt}\n\n{record['input']}"
        messages = [{"role": "user", "content": prompt},
                    {"role": "assistant", "content": str(record.get("output", record.get("response")))}]
    elif "text" in record and str(record["text"]).strip():
        messages = [{"role": "assistant", "content": str(record["text"])}]
    else:
        raise ValueError("unrecognised record: expected messages, prompt/response, instruction/output or text")
    raw_tools = record.get("tools")
    tools = None
    if raw_tools is not None:
        if isinstance(raw_tools, str):
            try:
                raw_tools = json.loads(raw_tools)
            except json.JSONDecodeError as exc:
                raise ValueError(f"tools must contain valid JSON: {exc}") from exc
        if not isinstance(raw_tools, list) or any(not isinstance(item, dict) for item in raw_tools):
            raise ValueError("tools must be a list of JSON tool definitions")
        tools = raw_tools

    known = {
        "messages", "conversation", "chat", "prompt", "response",
        "instruction", "input", "output", "text", "tools",
    }
    metadata = {key: value for key, value in record.items() if key not in known}
    result = {"messages": messages}
    if tools is not None:
        result["tools"] = tools
    if metadata:
        result["metadata"] = metadata
    return result

def _canonical_line(record: dict[str, Any]) -> str:
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)

def find_prepared_dataset(
    source: str | Path, output_root: str | Path,
    train_ratio: float = 0.8, validation_ratio: float = 0.1, test_ratio: float = 0.1,
    seed: int = 42, deduplicate: bool = True,
) -> dict[str, Any] | None:
    """Return an existing prepared dataset when its source and settings match exactly."""
    input_path = Path(source).expanduser().resolve()
    if not input_path.is_file():
        return None
    source_digest = hashlib.sha256()
    with input_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            source_digest.update(chunk)
    expected_ratios = {
        "train": train_ratio, "validation": validation_ratio, "test": test_ratio,
    }
    root = Path(output_root).expanduser().resolve()
    if not root.is_dir():
        return None
    for manifest_path in sorted(root.glob("*/manifest.json"), reverse=True):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                continue
            if manifest.get("source_sha256") != source_digest.hexdigest():
                continue
            if manifest.get("ratios") != expected_ratios or manifest.get("seed") != seed:
                continue
            if manifest.get("deduplication", {}).get("enabled") is not deduplicate:
                continue
            splits = manifest.get("splits", {})
            paths = {name: manifest_path.parent / splits[name]["path"]
                     for name in ("train", "validation", "test")}
            invalid_info = manifest.get("invalid_file", {})
            invalid_path = manifest_path.parent / invalid_info.get("path", "invalid.jsonl")
            if not all(path.is_file() for path in paths.values()) or not invalid_path.is_file():
                continue
            counts = {name: int(splits[name]["rows"]) for name in paths}
            counts["invalid"] = int(invalid_info.get("rows", manifest.get("invalid_records", 0)))
            return {
                "dataset_id": manifest.get("dataset_id", manifest_path.parent.name),
                "output_dir": manifest_path.parent,
                "manifest_path": manifest_path,
                "split_paths": paths,
                "counts": counts,
                "duplicates_removed": int(manifest.get("duplicates_removed", 0)),
                "source_records": int(manifest.get("source_records", 0)),
                "reused": True,
            }
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            continue
    return None


def prepare_dataset(
    source: str | Path, output_root: str | Path,
    train_ratio: float = 0.8, validation_ratio: float = 0.1, test_ratio: float = 0.1,
    seed: int = 42, deduplicate: bool = True, cancel_event: Any = None, progress: Any = None,
) -> dict[str, Any]:
    """Normalise, optionally exact-deduplicate and deterministically split a JSONL dataset."""
    ratios = (train_ratio, validation_ratio, test_ratio)
    if any(value < 0 or value > 1 for value in ratios) or abs(sum(ratios) - 1.0) > 1e-8:
        raise DatasetImportError("Train, validation and test ratios must be between 0 and 1 and sum to 1.")
    input_path = Path(source).expanduser().resolve()
    if not input_path.is_file() or input_path.suffix.lower() not in {".jsonl", ".ndjson"}:
        raise DatasetImportError("Preparation requires an existing JSONL or NDJSON file.")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output_id = f"{safe_dataset_component(input_path.stem)}-prepared-{stamp}"
    destination = Path(output_root).expanduser().resolve() / output_id
    destination.mkdir(parents=True, exist_ok=False)
    names = ("train", "validation", "test", "invalid")
    paths = {name: destination / f"{name}.jsonl" for name in names}
    counts = dict.fromkeys(names, 0)
    digests = {name: hashlib.sha256() for name in names}
    seen: set[str] = set()
    source_digest = hashlib.sha256()
    source_manifest_path = input_path.parent / "manifest.json"
    source_manifest: dict[str, Any] = {}
    if source_manifest_path.is_file():
        try:
            loaded_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded_manifest, dict):
                source_manifest = loaded_manifest
        except (OSError, json.JSONDecodeError):
            source_manifest = {}
    with input_path.open("rb") as hash_handle:
        for chunk in iter(lambda: hash_handle.read(1024 * 1024), b""):
            source_digest.update(chunk)
    duplicates = 0
    processed = 0
    try:
        handles = {name: paths[name].open("w", encoding="utf-8", newline="\n") for name in names}
        try:
            with input_path.open("r", encoding="utf-8-sig") as source_handle:
                for line_number, line in enumerate(source_handle, 1):
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Dataset preparation cancelled.")
                    if not line.strip():
                        continue
                    processed += 1
                    try:
                        raw = json.loads(line)
                        if not isinstance(raw, dict):
                            raise ValueError("record must be a JSON object")
                        # Blank text rows are structural separators in corpora
                        # such as WikiText, not malformed training examples.
                        if "text" in raw and not str(raw["text"]).strip():
                            continue
                        normalised = normalise_record(raw)
                        canonical = _canonical_line(normalised)
                        fingerprint_record = {"messages": normalised["messages"]}
                        if "tools" in normalised:
                            fingerprint_record["tools"] = normalised["tools"]
                        fingerprint_payload = _canonical_line(fingerprint_record)
                        fingerprint = hashlib.sha256(fingerprint_payload.encode("utf-8")).hexdigest()
                        if deduplicate:
                            if fingerprint in seen:
                                duplicates += 1
                                continue
                            seen.add(fingerprint)
                        bucket = int(hashlib.sha256(f"{seed}:{fingerprint}".encode()).hexdigest()[:16], 16) / 0xFFFFFFFFFFFFFFFF
                        if bucket < train_ratio:
                            target = "train"
                        elif bucket < train_ratio + validation_ratio:
                            target = "validation"
                        else:
                            target = "test"
                        output_line = canonical
                    except (json.JSONDecodeError, ValueError, TypeError) as exc:
                        target = "invalid"
                        output_line = _canonical_line({"line": line_number, "error": str(exc), "raw": line.rstrip("\n")})
                    handles[target].write(output_line + "\n")
                    digests[target].update((output_line + "\n").encode("utf-8"))
                    counts[target] += 1
                    if progress is not None and processed % 100 == 0:
                        progress(0, f"Prepared {processed:,} source records")
        finally:
            for handle in handles.values():
                handle.close()
        valid = counts["train"] + counts["validation"] + counts["test"]
        if valid == 0:
            raise DatasetImportError("No valid training records were found; see invalid.jsonl.")
        manifest = {
            "schema_version": 1, "dataset_id": output_id, "source_path": str(input_path),
            "created_at": datetime.now(UTC).isoformat(), "seed": seed,
            "source_sha256": source_digest.hexdigest(),
            "source_license": source_manifest.get("license"),
            "source_manifest": str(source_manifest_path) if source_manifest else None,
            "ratios": {"train": train_ratio, "validation": validation_ratio, "test": test_ratio},
            "source_records": processed, "unique_valid_records": valid,
            "duplicates_removed": duplicates, "invalid_records": counts["invalid"],
            "splits": {name: {"path": paths[name].name, "rows": counts[name], "sha256": digests[name].hexdigest()}
                       for name in ("train", "validation", "test")},
            "invalid_file": {"path": paths["invalid"].name, "rows": counts["invalid"],
                             "sha256": digests["invalid"].hexdigest()},
            "deduplication": {"enabled": deduplicate, "method": "exact-message-sha256" if deduplicate else None},
            "normalisation": "messages-v1",
        }
        manifest_path = destination / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if progress is not None:
            progress(100, f"Prepared {valid:,} unique records")
        return {"dataset_id": output_id, "output_dir": destination, "manifest_path": manifest_path,
                "split_paths": {name: paths[name] for name in ("train", "validation", "test")},
                "counts": counts, "duplicates_removed": duplicates, "source_records": processed}
    except Exception:
        for path in destination.iterdir():
            path.unlink(missing_ok=True)
        try:
            destination.rmdir()
        except OSError:
            pass
        raise
