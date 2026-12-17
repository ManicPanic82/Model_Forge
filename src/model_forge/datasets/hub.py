"""Optional Hugging Face Hub dataset ingestion."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from model_forge.datasets.importer import DatasetImportError, ImportResult, safe_dataset_component


def import_hub_dataset(
    dataset_id: str,
    output_root: str | Path,
    configuration: str | None = None,
    split: str = "train",
    max_records: int = 0,
    cancel_event: Any = None,
    progress: Any = None,
) -> ImportResult:
    """Stream a Hub dataset into canonical JSONL without materialising it in RAM."""
    identifier = dataset_id.strip()
    if not identifier or "/" not in identifier:
        raise DatasetImportError("Enter a Hugging Face dataset ID in owner/dataset form.")
    if not split.strip():
        raise DatasetImportError("A dataset split is required.")
    if max_records < 0:
        raise DatasetImportError("Maximum records cannot be negative; use 0 for all records.")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise DatasetImportError(
            "Hugging Face import requires the optional datasets extra. "
            'Install it with: python -m pip install -e ".[datasets]"'
        ) from exc

    try:
        dataset = load_dataset(
            identifier,
            name=configuration.strip() or None if configuration else None,
            split=split.strip(),
            streaming=True,
        )
    except Exception as exc:
        raise DatasetImportError(f"Could not open Hub dataset {identifier}: {exc}") from exc

    license_name = None
    try:
        from huggingface_hub import HfApi
        info = HfApi().dataset_info(identifier)
        card_data = getattr(info, "card_data", None)
        if card_data is not None:
            license_name = getattr(card_data, "license", None)
            if isinstance(card_data, dict):
                license_name = card_data.get("license")
    except Exception:
        # Hub metadata is advisory; the import still records that it was not verified.
        pass

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    safe_id = safe_dataset_component(identifier.replace("/", "--"))
    safe_split = safe_dataset_component(split)
    dataset_id_out = f"{safe_id}-{safe_split}-{stamp}"
    destination = Path(output_root).expanduser().resolve() / dataset_id_out
    destination.mkdir(parents=True, exist_ok=False)
    output_path = destination / "records.jsonl"
    digest = hashlib.sha256()
    rows = 0
    try:
        with output_path.open("w", encoding="utf-8", newline="\n") as handle:
            for record in dataset:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Hugging Face dataset import cancelled.")
                line = json.dumps(dict(record), ensure_ascii=False, sort_keys=True, default=str)
                handle.write(line + "\n")
                digest.update((line + "\n").encode("utf-8"))
                rows += 1
                if progress is not None and rows % 100 == 0:
                    progress(0, f"Streamed {rows:,} records from {identifier}")
                if max_records > 0 and rows >= max_records:
                    break
        if rows == 0:
            raise DatasetImportError("The selected Hub dataset split contains no records.")
        checksum = digest.hexdigest()
        manifest_path = destination / "manifest.json"
        manifest = {
            "schema_version": 1,
            "dataset_id": dataset_id_out,
            "source": "huggingface_hub",
            "source_dataset_id": identifier,
            "configuration": configuration or None,
            "split": split,
            "imported_at": datetime.now(timezone.utc).isoformat(),
            "rows": rows,
            "max_records": max_records or None,
            "sha256": checksum,
            "canonical_format": "jsonl",
            "license": license_name,
            "license_note": "Check the dataset card and source terms before training or redistribution.",
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if progress is not None:
            progress(100, f"Imported {rows:,} records from {identifier}")
        return ImportResult(dataset_id_out, f"hf://datasets/{identifier}/{split}", output_path, manifest_path, rows, checksum)
    except Exception:
        output_path.unlink(missing_ok=True)
        (destination / "manifest.json").unlink(missing_ok=True)
        try:
            destination.rmdir()
        except OSError:
            pass
        raise
