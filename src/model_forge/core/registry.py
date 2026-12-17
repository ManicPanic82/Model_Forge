"""SQLite-backed artifact registry with reproducible hashes and lineage."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
ARTIFACT_TYPES = frozenset({
    "base_model",
    "adapter",
    "checkpoint",
    "merged_model",
    "tokenizer",
    "dataset",
    "evaluation",
    "release",
})
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class RegistryError(RuntimeError):
    """Registry storage, schema or lineage failure."""


@dataclass(frozen=True)
class ArtifactRecord:
    artifact_id: str
    name: str
    artifact_type: str
    path: str
    sha256: str
    parent_id: str | None
    metadata: dict[str, Any]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvaluationRecord:
    evaluation_id: str
    artifact_id: str | None
    report_path: str
    dataset_sha256: str | None
    metrics: dict[str, Any]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def hash_artifact(path: str | Path, cancel_event: threading.Event | None = None) -> str:
    """Hash a file or directory deterministically, streaming file contents."""
    target = Path(path).expanduser().resolve(strict=True)
    digest = hashlib.sha256()

    def update_file(file_path: Path, relative_name: str) -> None:
        digest.update(relative_name.encode("utf-8"))
        digest.update(b"\0")
        with file_path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Artifact hashing cancelled.")
                digest.update(chunk)

    if target.is_file():
        with target.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Artifact hashing cancelled.")
                digest.update(chunk)
    elif target.is_dir():
        files = sorted(target.rglob("*"), key=lambda item: item.relative_to(target).as_posix())
        for file_path in files:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Artifact hashing cancelled.")
            if file_path.is_symlink():
                raise RegistryError(f"Artifact contains a symbolic link: {file_path}")
            if file_path.is_file():
                update_file(file_path, file_path.relative_to(target).as_posix())
    else:
        raise RegistryError("Artifact path must be a file or directory.")
    return digest.hexdigest()


class ArtifactRegistry:
    """Thread-safe SQLite registry. Each operation owns its connection."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path).expanduser().resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialise()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def _initialise(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise RegistryError(
                    f"Registry schema version {version} is newer than supported {SCHEMA_VERSION}."
                )
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS artifacts (
                    artifact_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    artifact_type TEXT NOT NULL,
                    path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    parent_id TEXT,
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(parent_id) REFERENCES artifacts(artifact_id) ON DELETE RESTRICT
                );
                CREATE INDEX IF NOT EXISTS idx_artifacts_created
                    ON artifacts(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_artifacts_type
                    ON artifacts(artifact_type);
                CREATE INDEX IF NOT EXISTS idx_artifacts_parent
                    ON artifacts(parent_id);
                CREATE TABLE IF NOT EXISTS evaluations (
                    evaluation_id TEXT PRIMARY KEY,
                    artifact_id TEXT,
                    report_path TEXT NOT NULL,
                    dataset_sha256 TEXT,
                    metrics_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(artifact_id) REFERENCES artifacts(artifact_id) ON DELETE RESTRICT
                );
                CREATE INDEX IF NOT EXISTS idx_evaluations_created
                    ON evaluations(created_at DESC);
                """
            )
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @staticmethod
    def _artifact_from_row(row: sqlite3.Row) -> ArtifactRecord:
        return ArtifactRecord(
            artifact_id=row["artifact_id"],
            name=row["name"],
            artifact_type=row["artifact_type"],
            path=row["path"],
            sha256=row["sha256"],
            parent_id=row["parent_id"],
            metadata=json.loads(row["metadata_json"]),
            created_at=row["created_at"],
        )

    def register_artifact(
        self,
        name: str,
        artifact_type: str,
        path: str | Path,
        *,
        parent_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        sha256: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ArtifactRecord:
        if not isinstance(name, str) or not name.strip() or len(name) > 128:
            raise ValueError("Artifact name must contain 1 to 128 characters.")
        if artifact_type not in ARTIFACT_TYPES:
            raise ValueError(f"Unsupported artifact type: {artifact_type!r}")
        target = Path(path).expanduser().resolve(strict=True)
        if not target.is_file() and not target.is_dir():
            raise ValueError("Artifact path must be a file or directory.")
        if sha256 is None:
            sha256 = hash_artifact(target, cancel_event)
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Artifact registration cancelled.")
        if not isinstance(sha256, str) or not _SHA256.fullmatch(sha256):
            raise ValueError("Artifact SHA-256 must be 64 lowercase hexadecimal characters.")
        metadata = metadata or {}
        if not isinstance(metadata, dict):
            raise ValueError("Artifact metadata must be a JSON object.")
        try:
            metadata_json = json.dumps(metadata, ensure_ascii=False, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Artifact metadata must be JSON-compatible: {exc}") from exc

        record = ArtifactRecord(
            artifact_id=uuid.uuid4().hex,
            name=name.strip(),
            artifact_type=artifact_type,
            path=str(target),
            sha256=sha256,
            parent_id=parent_id,
            metadata=metadata,
            created_at=datetime.now(UTC).isoformat(),
        )
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO artifacts
                    (artifact_id, name, artifact_type, path, sha256, parent_id, metadata_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.artifact_id, record.name, record.artifact_type,
                        record.path, record.sha256, record.parent_id,
                        metadata_json, record.created_at,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise RegistryError(f"Artifact registration failed: {exc}") from exc
        return record

    def get_artifact(self, artifact_id: str) -> ArtifactRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM artifacts WHERE artifact_id = ?", (artifact_id,)
            ).fetchone()
        return self._artifact_from_row(row) if row else None

    def list_artifacts(
        self,
        *,
        artifact_type: str | None = None,
        limit: int = 200,
    ) -> list[ArtifactRecord]:
        if not 1 <= limit <= 1000:
            raise ValueError("Artifact listing limit must be between 1 and 1000.")
        with self._connect() as connection:
            if artifact_type is None:
                rows = connection.execute(
                    "SELECT * FROM artifacts ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM artifacts WHERE artifact_type = ? "
                    "ORDER BY created_at DESC LIMIT ?",
                    (artifact_type, limit),
                ).fetchall()
        return [self._artifact_from_row(row) for row in rows]

    def get_lineage(self, artifact_id: str, *, max_depth: int = 64) -> list[ArtifactRecord]:
        if not 1 <= max_depth <= 256:
            raise ValueError("Lineage depth must be between 1 and 256.")
        lineage: list[ArtifactRecord] = []
        seen: set[str] = set()
        current_id: str | None = artifact_id
        while current_id is not None:
            if current_id in seen:
                raise RegistryError("Artifact lineage contains a cycle.")
            if len(lineage) >= max_depth:
                raise RegistryError("Artifact lineage exceeds the configured depth limit.")
            seen.add(current_id)
            record = self.get_artifact(current_id)
            if record is None:
                if not lineage:
                    raise KeyError(f"Unknown artifact ID: {artifact_id}")
                raise RegistryError(f"Artifact parent is missing: {current_id}")
            lineage.append(record)
            current_id = record.parent_id
        return lineage

    def register_evaluation(
        self,
        report_path: str | Path,
        *,
        artifact_id: str | None = None,
    ) -> EvaluationRecord:
        path = Path(report_path).expanduser().resolve(strict=True)
        if not path.is_file():
            raise ValueError("Evaluation report must be a file.")
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read evaluation report: {exc}") from exc
        if not isinstance(report, dict) or report.get("schema_version") != 1:
            raise ValueError("Evaluation report has an unsupported schema.")
        if report.get("status") not in {"completed", "completed_with_errors"}:
            raise ValueError("Only completed evaluation reports can be registered.")
        if artifact_id is not None and self.get_artifact(artifact_id) is None:
            raise KeyError(f"Unknown artifact ID: {artifact_id}")
        dataset = report.get("dataset", {})
        results = report.get("results", {})
        if not isinstance(dataset, dict) or not isinstance(results, dict):
            raise ValueError("Evaluation report dataset and results sections must be objects.")
        metrics = results.get("aggregate", {})
        if not isinstance(metrics, dict):
            raise ValueError("Evaluation report aggregate metrics must be an object.")
        record = EvaluationRecord(
            evaluation_id=uuid.uuid4().hex,
            artifact_id=artifact_id,
            report_path=str(path),
            dataset_sha256=dataset.get("source_sha256"),
            metrics=metrics,
            created_at=datetime.now(UTC).isoformat(),
        )
        metrics_json = json.dumps(record.metrics, ensure_ascii=False, sort_keys=True, allow_nan=False)
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO evaluations
                    (evaluation_id, artifact_id, report_path, dataset_sha256, metrics_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.evaluation_id, record.artifact_id, record.report_path,
                        record.dataset_sha256, metrics_json, record.created_at,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise RegistryError(f"Evaluation registration failed: {exc}") from exc
        return record

    def list_evaluations(self, *, artifact_id: str | None = None, limit: int = 200) -> list[EvaluationRecord]:
        if not 1 <= limit <= 1000:
            raise ValueError("Evaluation listing limit must be between 1 and 1000.")
        with self._connect() as connection:
            if artifact_id is None:
                rows = connection.execute(
                    "SELECT * FROM evaluations ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM evaluations WHERE artifact_id = ? "
                    "ORDER BY created_at DESC LIMIT ?",
                    (artifact_id, limit),
                ).fetchall()
        return [
            EvaluationRecord(
                evaluation_id=row["evaluation_id"],
                artifact_id=row["artifact_id"],
                report_path=row["report_path"],
                dataset_sha256=row["dataset_sha256"],
                metrics=json.loads(row["metrics_json"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]
