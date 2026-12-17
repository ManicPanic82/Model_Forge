"""Model Registry UI for artifact lineage and integrity hashes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from model_forge.core.jobs import JobManager
from model_forge.core.registry import ARTIFACT_TYPES, ArtifactRegistry
from model_forge.core.settings import SettingsStore


class RegistryPage(QWidget):
    """Browse, register and inspect local model-development artifacts."""

    def __init__(
        self,
        jobs: JobManager,
        *,
        registry: ArtifactRegistry | None = None,
    ) -> None:
        super().__init__()
        self._jobs = jobs
        self._job_id: str | None = None
        if registry is None:
            paths = SettingsStore().load_paths()
            self._database_path = paths.workspace / "registry.sqlite3"
        else:
            self._database_path = registry.database_path
        self._registry = registry

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(12)

        heading = QLabel("Model Registry")
        heading.setStyleSheet("font-size: 22px; font-weight: 600;")
        intro = QLabel(
            "Register base models, adapters, checkpoints, datasets and evaluation reports. "
            "Every entry receives a reproducible SHA-256 fingerprint and optional parent lineage."
        )
        intro.setWordWrap(True)
        self.database_label = QLabel(f"Registry database: {self._registry.database_path}")
        self.database_label.setWordWrap(True)

        form = QFormLayout()
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("Human-readable artifact name")
        self.type_combo = QComboBox()
        labels = {
            "base_model": "Base model",
            "adapter": "Adapter",
            "checkpoint": "Checkpoint",
            "merged_model": "Merged model",
            "tokenizer": "Tokenizer",
            "dataset": "Dataset",
            "evaluation": "Evaluation report",
            "release": "Release",
        }
        for value in sorted(ARTIFACT_TYPES):
            self.type_combo.addItem(labels.get(value, value), value)
        self.path_input = QLineEdit()
        self.path_input.setPlaceholderText("Choose a model, dataset or report file/folder")
        browse_file = QPushButton("File")
        browse_file.clicked.connect(self._browse_file)
        browse_folder = QPushButton("Folder")
        browse_folder.clicked.connect(self._browse_folder)
        path_row = QWidget()
        path_layout = QHBoxLayout(path_row)
        path_layout.setContentsMargins(0, 0, 0, 0)
        path_layout.addWidget(self.path_input, 1)
        path_layout.addWidget(browse_file)
        path_layout.addWidget(browse_folder)
        self.parent_checkbox = QCheckBox("Use selected registry entry as parent")
        form.addRow("Artifact name", self.name_input)
        form.addRow("Artifact type", self.type_combo)
        form.addRow("Artifact path", path_row)
        form.addRow("", self.parent_checkbox)

        controls = QHBoxLayout()
        self.register_button = QPushButton("Register artifact")
        self.register_button.clicked.connect(self.register_artifact)
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_registration)
        controls.addWidget(self.register_button)
        controls.addWidget(self.refresh_button)
        controls.addWidget(self.cancel_button)
        controls.addStretch(1)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Name", "Type", "SHA-256", "Parent", "Path"])
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._show_selection)
        self.details = QTextEdit()
        self.details.setReadOnly(True)
        self.details.setPlaceholderText("Select an artifact to inspect its metadata and lineage.")
        self.status = QLabel("Ready.")

        layout.addWidget(heading)
        layout.addWidget(intro)
        layout.addWidget(self.database_label)
        layout.addLayout(form)
        layout.addLayout(controls)
        layout.addWidget(self.table, 2)
        layout.addWidget(QLabel("Artifact details"))
        layout.addWidget(self.details, 1)
        layout.addWidget(self.status)

        self._jobs.job_progress.connect(self._on_progress)
        self._jobs.job_succeeded.connect(self._on_success)
        self._jobs.job_failed.connect(self._on_failure)
        self._jobs.job_cancelled.connect(self._on_cancelled)
        self.refresh()

    def _browse_file(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(self, "Choose artifact file", self.path_input.text())
        if selected:
            self.path_input.setText(selected)
            if not self.name_input.text().strip():
                self.name_input.setText(Path(selected).stem)

    def _browse_folder(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self, "Choose artifact folder", self.path_input.text()
        )
        if selected:
            self.path_input.setText(selected)
            if not self.name_input.text().strip():
                self.name_input.setText(Path(selected).name)

    def _get_registry(self) -> ArtifactRegistry:
        if self._registry is None:
            self._registry = ArtifactRegistry(self._database_path)
        return self._registry

    def refresh(self) -> None:
        if self._registry is None and self._database_path.is_file():
            self._registry = ArtifactRegistry(self._database_path)
        records = self._registry.list_artifacts(limit=500) if self._registry else []
        self.table.setRowCount(len(records))
        for row, record in enumerate(records):
            values = [
                record.name,
                record.artifact_type,
                record.sha256,
                record.parent_id or "",
                record.path,
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 0:
                    item.setData(Qt.ItemDataRole.UserRole, record.artifact_id)
                self.table.setItem(row, column, item)
        self.table.resizeColumnsToContents()
        self.status.setText(f"{len(records)} artifact(s) registered.")

    def _selected_artifact_id(self) -> str | None:
        selected = self.table.selectedItems()
        if not selected:
            return None
        return selected[0].data(Qt.ItemDataRole.UserRole)

    def _show_selection(self) -> None:
        artifact_id = self._selected_artifact_id()
        if not artifact_id:
            self.details.clear()
            return
        if self._registry is None:
            self.details.clear()
            return
        try:
            lineage = self._registry.get_lineage(artifact_id)
        except Exception as exc:
            self.details.setPlainText(str(exc))
            return
        lines = []
        for index, record in enumerate(lineage):
            lines.extend([
                f"{'Parent' if index else 'Selected artifact'}: {record.name}",
                f"Type: {record.artifact_type}",
                f"Path: {record.path}",
                f"SHA-256: {record.sha256}",
                f"Created: {record.created_at}",
                f"Metadata: {record.metadata}",
                "",
            ])
        self.details.setPlainText("\n".join(lines))

    def register_artifact(self) -> None:
        name = self.name_input.text().strip()
        artifact_type = self.type_combo.currentData()
        path = Path(self.path_input.text()).expanduser()
        if not name:
            QMessageBox.information(self, "Name required", "Enter an artifact name.")
            return
        if not path.exists():
            QMessageBox.information(self, "Path required", "Choose an existing file or folder.")
            return
        parent_id = self._selected_artifact_id() if self.parent_checkbox.isChecked() else None

        def operation(cancel: Any, report: Any) -> dict[str, Any]:
            report(0, "Hashing artifact contents...")
            record = self._get_registry().register_artifact(
                name,
                artifact_type,
                path,
                parent_id=parent_id,
                cancel_event=cancel,
            )
            report(100, "Artifact registered.")
            return record.to_dict()

        self._job_id = self._jobs.submit(f"Register artifact: {name}", operation)
        self.register_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.status.setText("Artifact hashing and registration queued...")

    def cancel_registration(self) -> None:
        if self._job_id and self._jobs.cancel(self._job_id):
            self.status.setText("Cancellation requested.")

    def _on_progress(self, job_id: str, percent: int, message: str) -> None:
        if job_id == self._job_id:
            self.status.setText(message)

    def _on_success(self, job_id: str, result: object) -> None:
        if job_id != self._job_id:
            return
        self._finish()
        payload = result if isinstance(result, dict) else {}
        self.name_input.clear()
        self.path_input.clear()
        self.parent_checkbox.setChecked(False)
        self.refresh()
        self.status.setText(f"Registered {payload.get('name', 'artifact')} successfully.")

    def _on_failure(self, job_id: str, details: str) -> None:
        if job_id != self._job_id:
            return
        self._finish()
        self.status.setText(f"Registration failed: {details}")

    def _on_cancelled(self, job_id: str) -> None:
        if job_id != self._job_id:
            return
        self._finish()
        self.status.setText("Artifact registration cancelled.")

    def _finish(self) -> None:
        self.register_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self._job_id = None
