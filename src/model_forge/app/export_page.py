"""Export Centre for portable, honest Model Forge checkpoint bundles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from model_forge.app.workspace_state import WorkspaceState
from model_forge.core.jobs import JobManager
from model_forge.core.settings import SettingsStore
from model_forge.exporting import create_checkpoint_bundle


class ExportPage(QWidget):
    """Package a native resumable checkpoint with its exact config and tokenizer."""

    def __init__(self, jobs: JobManager, workspace: WorkspaceState) -> None:
        super().__init__()
        self._jobs = jobs
        self._workspace = workspace
        self._job_id: str | None = None
        self._autofilled_paths: dict[str, str] = {}
        paths = SettingsStore().load_paths()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(12)
        heading = QLabel("Export Centre")
        heading.setStyleSheet("font-size: 22px; font-weight: 600;")
        intro = QLabel(
            "Create a portable Model Forge checkpoint bundle containing the resumable "
            "training state, architecture configuration, exact tokenizer and SHA-256 "
            "provenance. This is not yet a Hugging Face, GGUF or Ollama inference export."
        )
        intro.setWordWrap(True)
        layout.addWidget(heading)
        layout.addWidget(intro)

        form = QFormLayout()
        self.name_input = QLineEdit("Forge model")
        self.description_input = QTextEdit()
        self.description_input.setMaximumHeight(72)
        self.description_input.setPlaceholderText("Purpose, dataset notes and known limitations")
        self.checkpoint_input = QLineEdit()
        self.config_input = QLineEdit()
        self.tokenizer_input = QLineEdit()
        self.output_input = QLineEdit(str(paths.outputs / "bundles"))
        form.addRow("Bundle name", self.name_input)
        form.addRow("Description", self.description_input)
        form.addRow("Training checkpoint", self._path_row(self.checkpoint_input, self._browse_checkpoint))
        form.addRow("Architecture config", self._path_row(self.config_input, self._browse_config))
        form.addRow("Tokenizer directory", self._path_row(self.tokenizer_input, self._browse_tokenizer))
        form.addRow("Output folder", self._path_row(self.output_input, self._browse_output))
        layout.addLayout(form)

        warning = QLabel(
            "Safety note: checkpoints are trusted local PyTorch files. Do not load or share "
            "checkpoint files from untrusted sources. Export copies the file without executing it."
        )
        warning.setWordWrap(True)
        layout.addWidget(warning)
        controls = QHBoxLayout()
        self.export_button = QPushButton("Create checkpoint bundle")
        self.export_button.clicked.connect(self.export_bundle)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_export)
        controls.addWidget(self.export_button)
        controls.addWidget(self.cancel_button)
        controls.addStretch(1)
        layout.addLayout(controls)
        self.status = QLabel("Ready.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addStretch(1)

        self._sync_workspace()
        self._workspace.changed.connect(self._sync_workspace)
        self._jobs.job_progress.connect(self._on_progress)
        self._jobs.job_succeeded.connect(self._on_success)
        self._jobs.job_failed.connect(self._on_failure)
        self._jobs.job_cancelled.connect(self._on_cancelled)

    def _path_row(self, field: QLineEdit, callback: Any) -> QWidget:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(field, 1)
        button = QPushButton("Browse")
        button.clicked.connect(callback)
        layout.addWidget(button)
        return row

    def _sync_workspace(self) -> None:
        checkpoint = ""
        if self._workspace.last_run_path:
            candidate = Path(self._workspace.last_run_path) / "latest_checkpoint.pt"
            if candidate.is_file():
                checkpoint = str(candidate)
        config = self._workspace.config_path
        if config and not Path(config).is_file():
            config = ""
        tokenizer = self._workspace.tokenizer_path
        if tokenizer and not Path(tokenizer).is_dir():
            tokenizer = ""

        candidates = {
            "checkpoint": (self.checkpoint_input, checkpoint),
            "config": (self.config_input, config),
            "tokenizer": (self.tokenizer_input, tokenizer),
        }
        for key, (field, candidate) in candidates.items():
            previous = self._autofilled_paths.get(key, "")
            current = field.text()
            if not current or current == previous:
                field.setText(candidate)
                self._autofilled_paths[key] = candidate

    def _browse_checkpoint(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self, "Choose training checkpoint", self.checkpoint_input.text(), "PyTorch checkpoint (*.pt *.pth)"
        )
        if selected:
            self.checkpoint_input.setText(selected)

    def _browse_config(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self, "Choose architecture configuration", self.config_input.text(), "JSON (*.json)"
        )
        if selected:
            self.config_input.setText(selected)

    def _browse_tokenizer(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self, "Choose tokenizer directory", self.tokenizer_input.text()
        )
        if selected:
            self.tokenizer_input.setText(selected)

    def _browse_output(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self, "Choose output folder", self.output_input.text()
        )
        if selected:
            self.output_input.setText(selected)

    def export_bundle(self) -> None:
        if self._job_id:
            return
        name = self.name_input.text().strip()
        checkpoint = self.checkpoint_input.text().strip()
        config = self.config_input.text().strip()
        tokenizer = self.tokenizer_input.text().strip()
        output = self.output_input.text().strip()
        if not all((name, checkpoint, config, tokenizer, output)):
            QMessageBox.information(self, "Missing details", "Choose a name, checkpoint, config, tokenizer and output folder.")
            return
        description = self.description_input.toPlainText()

        def operation(cancel: Any, report: Any) -> dict[str, Any]:
            return create_checkpoint_bundle(
                checkpoint, config, tokenizer, output,
                model_name=name, description=description,
                cancel_event=cancel, progress=report,
            )

        self._job_id = self._jobs.submit(f"Export checkpoint bundle: {name}", operation)
        self.export_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.status.setText("Checkpoint bundle export queued...")

    def cancel_export(self) -> None:
        if self._job_id and self._jobs.cancel(self._job_id):
            self.status.setText("Cancellation requested.")

    def _on_progress(self, job_id: str, percent: int, message: str) -> None:
        if job_id == self._job_id:
            self.status.setText(f"{percent}%  {message}")

    def _on_success(self, job_id: str, result: object) -> None:
        if job_id != self._job_id:
            return
        self._finish()
        payload = result if isinstance(result, dict) else {}
        self.status.setText(
            f"Bundle created: {payload.get('bundle_path', 'unknown path')} "
            f"({payload.get('files', 0)} files)."
        )

    def _on_failure(self, job_id: str, details: str) -> None:
        if job_id == self._job_id:
            self._finish()
            self.status.setText(f"Export failed: {details}")

    def _on_cancelled(self, job_id: str) -> None:
        if job_id == self._job_id:
            self._finish()
            self.status.setText("Export cancelled. No partial bundle was retained.")

    def _finish(self) -> None:
        self._job_id = None
        self.export_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
