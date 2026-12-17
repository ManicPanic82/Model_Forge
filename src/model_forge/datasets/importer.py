"""Dependency-light local dataset inspection and canonical JSONL import."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def safe_dataset_component(value: str) -> str:
    """Return a filesystem-safe single path component."""
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in value.strip())
    cleaned = cleaned.strip(".-").replace("..", "-")
    return cleaned[:100] or "dataset"

SUPPORTED_SUFFIXES = {".csv", ".json", ".jsonl", ".ndjson", ".txt", ".parquet"}


@dataclass(frozen=True)
class DatasetPreview:
    source: Path
    format: str
    rows_sampled: int
    columns: tuple[str, ...]
    samples: tuple[dict[str, Any], ...]
    total_rows: int | None


@dataclass(frozen=True)
class ImportResult:
    dataset_id: str
    source: str
    output_path: Path
    manifest_path: Path
    rows_written: int
    sha256: str


class DatasetImportError(ValueError):
    """Raised when a source dataset cannot be inspected or imported."""


def _iter_records(path: Path) -> Iterator[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        with path.open("r", encoding="utf-8-sig") as handle:
            for line in handle:
                text = line.strip()
                if text:
                    yield {"text": text}
        return
    if suffix in {".jsonl", ".ndjson"}:
        with path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DatasetImportError(f"Invalid JSON on line {line_number}: {exc}") from exc
                if not isinstance(item, dict):
                    raise DatasetImportError(f"Line {line_number} must contain a JSON object.")
                yield item
        return
    if suffix == ".json":
        with path.open("r", encoding="utf-8-sig") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict):
            payload = payload.get("data", payload.get("records", [payload]))
        if not isinstance(payload, list):
            raise DatasetImportError("JSON must contain an array of objects or an object with data/records.")
        for index, item in enumerate(payload):
            if not isinstance(item, dict):
                raise DatasetImportError(f"JSON item {index} is not an object.")
            yield item
        return
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for item in csv.DictReader(handle):
                yield dict(item)
        return
    if suffix == ".parquet":
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise DatasetImportError(
                "Parquet import requires the optional datasets extra. Install the datasets extra to enable it."
            ) from exc
        try:
            dataset = load_dataset(
                "parquet", data_files={"train": str(path)}, split="train", streaming=True
            )
            for item in dataset:
                yield dict(item)
        except Exception as exc:
            raise DatasetImportError(f"Could not read Parquet dataset {path}: {exc}") from exc
        return
    raise DatasetImportError(f"Unsupported file type: {suffix or '(no extension)'}")


def inspect_dataset(path: str | Path, sample_size: int = 8) -> DatasetPreview:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise DatasetImportError(f"Dataset file does not exist: {source}")
    if source.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise DatasetImportError(f"Unsupported file type: {source.suffix or '(no extension)'}")
    samples: list[dict[str, Any]] = []
    total: int | None = None
    try:
        limit = max(1, sample_size)
        for index, record in enumerate(_iter_records(source)):
            if index >= limit:
                break
            samples.append(record)
    except (OSError, UnicodeError, json.JSONDecodeError, csv.Error) as exc:
        raise DatasetImportError(str(exc)) from exc
    if source.suffix.lower() == ".txt":
        with source.open("r", encoding="utf-8-sig") as handle:
            total = sum(1 for line in handle if line.strip())
    elif source.suffix.lower() in {".json", ".csv"}:
        total = _count_records(source)
    columns = tuple(dict.fromkeys(key for sample in samples for key in sample))
    return DatasetPreview(source, source.suffix.lower().lstrip("."), len(samples), columns, tuple(samples), total)


def _count_records(path: Path) -> int:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return max(0, sum(1 for _ in csv.DictReader(handle)))
    with path.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        return len(payload)
    if isinstance(payload, dict):
        records = payload.get("data", payload.get("records"))
        return len(records) if isinstance(records, list) else 1
    return 0


def import_dataset(
    source: str | Path,
    output_root: str | Path,
    cancel_event: Any = None,
    progress: Any = None,
) -> ImportResult:
    path = Path(source).expanduser().resolve()
    if path.is_dir():
        raise DatasetImportError(
            f"A folder was selected instead of a dataset file: {path}. "
            "Choose a supported file inside the folder."
        )
    if not path.is_file():
        raise DatasetImportError(f"Dataset file does not exist: {path}")
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise DatasetImportError(f"Unsupported file type: {path.suffix or '(no extension)'}")

    digest = hashlib.sha256()
    dataset_id = f"{safe_dataset_component(path.stem)}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    destination = Path(output_root).expanduser().resolve() / dataset_id
    destination.mkdir(parents=True, exist_ok=False)
    output_path = destination / "records.jsonl"
    rows = 0
    try:
        with output_path.open("w", encoding="utf-8", newline="\n") as handle:
            for record in _iter_records(path):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Dataset import cancelled.")
                line = json.dumps(record, ensure_ascii=False, sort_keys=True, default=str)
                handle.write(line + "\n")
                digest.update((line + "\n").encode("utf-8"))
                rows += 1
                if progress is not None and rows % 100 == 0:
                    progress(0, f"Imported {rows:,} records")
        if rows == 0:
            raise DatasetImportError("The source contains no records.")
        checksum = digest.hexdigest()
        manifest = {
            "schema_version": 1,
            "dataset_id": dataset_id,
            "source_path": str(path),
            "source_filename": path.name,
            "source_format": path.suffix.lower().lstrip("."),
            "imported_at": datetime.now(timezone.utc).isoformat(),
            "rows": rows,
            "sha256": checksum,
            "canonical_format": "jsonl",
            "license": None,
            "license_note": "Not inferred. Verify source licensing before training or redistribution.",
        }
        manifest_path = destination / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if progress is not None:
            progress(100, f"Imported {rows:,} records")
        return ImportResult(dataset_id, str(path), output_path, manifest_path, rows, checksum)
    except Exception:
        output_path.unlink(missing_ok=True)
        manifest_path = destination / "manifest.json"
        manifest_path.unlink(missing_ok=True)
        try:
            destination.rmdir()
        except OSError:
            pass
        raise
