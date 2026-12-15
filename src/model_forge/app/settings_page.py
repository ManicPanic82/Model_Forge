"""User-configurable workspace and cache locations."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from model_forge.core.settings import AppPaths, SettingsStore


class SettingsPage(QWidget):
    def __init__(self, store: SettingsStore | None = None) -> None:
        super().__init__()
        self._store = store or SettingsStore()
        paths = self._store.load_paths()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(14)

        heading = QLabel("Storage locations")
        heading.setStyleSheet("font-size: 22px; font-weight: 600;")
        explanation = QLabel(
            "Model weights, datasets, training outputs and workspace files are stored outside "
            "the source repository. Changing a location does not move existing files."
        )
        explanation.setWordWrap(True)

        form = QFormLayout()
        self.workspace_edit = self._path_row(form, "Workspace", paths.workspace)
        self.model_cache_edit = self._path_row(form, "Model cache", paths.model_cache)
        self.dataset_cache_edit = self._path_row(form, "Dataset cache", paths.dataset_cache)
        self.outputs_edit = self._path_row(form, "Training outputs", paths.outputs)

        self.save_button = QPushButton("Save locations")
        self.save_button.clicked.connect(self.save)
        self.status = QLabel("Changes are saved to the local application settings.")
        self.status.setWordWrap(True)

        layout.addWidget(heading)
        layout.addWidget(explanation)
        layout.addLayout(form)
        layout.addWidget(self.save_button)
        layout.addWidget(self.status)
        layout.addStretch(1)

    def _path_row(self, form: QFormLayout, label: str, value: Path) -> QLineEdit:
        edit = QLineEdit(str(value))
        browse = QPushButton("Browse")
        browse.clicked.connect(lambda: self._browse(edit))
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(edit, 1)
        row_layout.addWidget(browse)
        form.addRow(label, row)
        return edit

    @staticmethod
    def _browse(edit: QLineEdit) -> None:
        selected = QFileDialog.getExistingDirectory(
            edit,
            "Choose folder",
            edit.text(),
        )
        if selected:
            edit.setText(selected)

    def save(self) -> None:
        paths = AppPaths(
            workspace=Path(self.workspace_edit.text()).expanduser(),
            model_cache=Path(self.model_cache_edit.text()).expanduser(),
            dataset_cache=Path(self.dataset_cache_edit.text()).expanduser(),
            outputs=Path(self.outputs_edit.text()).expanduser(),
        )
        if any(not str(path).strip() for path in (
            self.workspace_edit.text(),
            self.model_cache_edit.text(),
            self.dataset_cache_edit.text(),
            self.outputs_edit.text(),
        )):
            self.status.setText("Enter a folder path in every field before saving.")
            return
        self._store.save_paths(paths)
        self.status.setText("Storage locations saved. Existing files have not been moved.")
