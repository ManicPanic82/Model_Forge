"""Dataset Studio: inspect local sources and import local or Hub datasets."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Signal, QUrl
from PySide6.QtGui import QDesktopServices

from PySide6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
    QPushButton, QPlainTextEdit, QScrollArea, QSpinBox, QVBoxLayout, QWidget,
    QTableWidget, QTableWidgetItem, QHeaderView,
)

from model_forge.core.jobs import JobManager
from model_forge.core.settings import SettingsStore
from model_forge.app.workspace_state import WorkspaceState
from model_forge.datasets.hub import import_hub_dataset
from model_forge.datasets.importer import DatasetImportError, import_dataset, inspect_dataset
from model_forge.datasets.transforms import find_prepared_dataset, prepare_dataset


def _prepare_dataset_with_reuse(
    source: str, output_root: Path, train: float, validation: float, test: float,
    seed: int, deduplicate: bool, cancel: object, report: object,
) -> dict:
    existing = find_prepared_dataset(
        source, output_root, train, validation, test, seed, deduplicate
    )
    if existing is not None:
        if report is not None:
            report(100, f"Reusing existing prepared dataset: {existing['dataset_id']}")
        return existing
    return prepare_dataset(
        source, output_root, train_ratio=train, validation_ratio=validation,
        test_ratio=test, seed=seed, deduplicate=deduplicate,
        cancel_event=cancel, progress=report,
    )


class DatasetPage(QWidget):
    navigation_requested = Signal(str)

    def __init__(self, jobs: JobManager, settings: SettingsStore | None = None, workspace: WorkspaceState | None = None) -> None:
        super().__init__()
        self._jobs = jobs
        self._settings = settings or SettingsStore()
        self._workspace = workspace
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(10)

        heading = QLabel("Dataset Studio")
        heading.setStyleSheet("font-size: 22px; font-weight: 600;")
        intro = QLabel(
            "Inspect local CSV, JSON, JSONL, TXT and optional Parquet files, or stream a "
            "Hugging Face dataset split. Imports create canonical JSONL copies and provenance manifests."
        )
        intro.setWordWrap(True)

        local_form = QFormLayout()
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("Choose a local dataset file")
        browse = QPushButton("Browse")
        browse.clicked.connect(self.browse)
        local_row = QHBoxLayout()
        local_row.addWidget(self.path_edit, 1)
        local_row.addWidget(browse)
        local_widget = QWidget()
        local_widget.setLayout(local_row)
        local_form.addRow("Local file", local_widget)
        inspect = QPushButton("Inspect local file")
        inspect.clicked.connect(self.inspect)
        import_button = QPushButton("Import local copy")
        import_button.clicked.connect(self.start_local_import)
        prepare_button = QPushButton("Prepare training splits")
        prepare_button.clicked.connect(self.start_prepare)

        preparation_form = QFormLayout()
        self.train_ratio = QDoubleSpinBox()
        self.train_ratio.setRange(1, 98)
        self.train_ratio.setDecimals(1)
        self.train_ratio.setValue(80)
        self.train_ratio.setSuffix("%")
        self.validation_ratio = QDoubleSpinBox()
        self.validation_ratio.setRange(1, 98)
        self.validation_ratio.setDecimals(1)
        self.validation_ratio.setValue(10)
        self.validation_ratio.setSuffix("%")
        self.test_ratio = QDoubleSpinBox()
        self.test_ratio.setRange(1, 98)
        self.test_ratio.setDecimals(1)
        self.test_ratio.setValue(10)
        self.test_ratio.setSuffix("%")
        self.split_seed = QSpinBox()
        self.split_seed.setRange(0, 2147483647)
        self.split_seed.setValue(42)
        self.deduplicate = QCheckBox("Remove exact duplicate records")
        self.deduplicate.setChecked(True)
        preparation_form.addRow("Training split", self.train_ratio)
        preparation_form.addRow("Validation split", self.validation_ratio)
        preparation_form.addRow("Test split", self.test_ratio)
        preparation_form.addRow("Random seed", self.split_seed)
        preparation_form.addRow("Deduplication", self.deduplicate)

        local_actions = QHBoxLayout()
        local_actions.addWidget(inspect)
        local_actions.addWidget(import_button)
        local_actions.addWidget(prepare_button)

        hub_form = QFormLayout()
        self.hub_id = QLineEdit()
        self.hub_id.setPlaceholderText("owner/dataset")
        self.hub_config = QLineEdit()
        self.hub_config.setPlaceholderText("Optional configuration")
        self.hub_split = QLineEdit("train")
        self.hub_limit = QSpinBox()
        self.hub_limit.setRange(0, 100000000)
        self.hub_limit.setValue(0)
        self.hub_limit.setToolTip("Set to 0 to import the complete selected split. Use a positive number only for a sample.")
        self.hub_limit.setSpecialValueText("All records")
        hub_form.addRow("Hugging Face dataset", self.hub_id)
        hub_form.addRow("Configuration", self.hub_config)
        hub_form.addRow("Split", self.hub_split)
        hub_form.addRow("Maximum records (0 = all)", self.hub_limit)
        hub_import = QPushButton("Stream and import from Hub")
        hub_import.clicked.connect(self.start_hub_import)

        self.next_step_button = QPushButton("Open Tokenizer Studio")
        self.next_step_button.hide()
        self.next_step_button.clicked.connect(lambda: self.navigation_requested.emit("Tokenizer Studio"))
        self.split_actions = QHBoxLayout()
        self.split_buttons: dict[str, QPushButton] = {}
        for split_name in ("train", "validation", "test", "invalid"):
            split_button = QPushButton(f"Open {split_name} split")
            split_button.setEnabled(False)
            split_button.clicked.connect(
                lambda checked=False, name=split_name: self._open_split_file(name)
            )
            self.split_buttons[split_name] = split_button
            self.split_actions.addWidget(split_button)
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setPlaceholderText("Dataset preview and import results appear here.")
        self.preview.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.schema_table = QTableWidget(0, 2)
        self.schema_table.setHorizontalHeaderLabels(["Field", "Detected type"])
        self.schema_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.schema_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.sample_table = QTableWidget(0, 0)
        self.sample_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.sample_table.setAlternatingRowColors(True)
        self.schema_table.setMaximumHeight(170)
        layout.addWidget(heading)
        layout.addWidget(intro)
        layout.addLayout(local_form)
        layout.addLayout(local_actions)
        layout.addWidget(QLabel("Training split preparation"))
        layout.addLayout(preparation_form)
        layout.addSpacing(8)
        layout.addWidget(QLabel("Hugging Face Hub"))
        layout.addLayout(hub_form)
        layout.addWidget(hub_import)
        layout.addWidget(self.next_step_button)
        layout.addLayout(self.split_actions)
        layout.addWidget(QLabel("Inspection summary"))
        layout.addWidget(self.preview)
        layout.addWidget(QLabel("Detected schema"))
        layout.addWidget(self.schema_table)
        layout.addWidget(QLabel("Sample records"))
        layout.addWidget(self.sample_table, 1)
        scroll_area.setWidget(content)
        outer_layout.addWidget(scroll_area)
        self._jobs.job_succeeded.connect(self._on_success)
        self._jobs.job_failed.connect(self._on_failure)

    def browse(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self, "Choose dataset", str(Path.home()),
            "Datasets (*.csv *.json *.jsonl *.ndjson *.txt *.parquet);;All files (*)",
        )
        if selected:
            self.path_edit.setText(selected)

    def inspect(self) -> None:
        selected = self.path_edit.text().strip()
        if not selected:
            QMessageBox.information(self, "Choose a dataset", "Select a dataset file first.")
            return
        source = Path(selected).expanduser()
        if source.is_dir():
            QMessageBox.information(
                self, "Choose a dataset file",
                "You selected a folder. Choose the dataset file inside it, such as records.jsonl.",
            )
            return
        if not source.is_file():
            QMessageBox.warning(self, "Dataset file not found", f"The selected file does not exist:\n{source}")
            return
        try:
            result = inspect_dataset(source)
            self.preview.setPlainText(
                f"Source: {result.source}\nFormat: {result.format.upper()}\n"
                f"Rows sampled: {result.rows_sampled}\n"
                f"Total rows: {result.total_rows if result.total_rows is not None else 'Not counted'}"
            )
            self.schema_table.setRowCount(len(result.columns))
            for row, column in enumerate(result.columns):
                values = [sample.get(column) for sample in result.samples if sample.get(column) is not None]
                detected = type(values[0]).__name__ if values else "unknown"
                self.schema_table.setItem(row, 0, QTableWidgetItem(str(column)))
                self.schema_table.setItem(row, 1, QTableWidgetItem(detected))
            self.sample_table.setColumnCount(len(result.columns))
            self.sample_table.setHorizontalHeaderLabels(list(result.columns))
            self.sample_table.setRowCount(len(result.samples))
            for row, sample in enumerate(result.samples):
                for column_index, column in enumerate(result.columns):
                    value = sample.get(column)
                    display = json.dumps(value, ensure_ascii=False, default=str) if isinstance(value, (dict, list)) else str(value if value is not None else "")
                    self.sample_table.setItem(row, column_index, QTableWidgetItem(display))
        except (DatasetImportError, OSError, ValueError) as exc:
            QMessageBox.warning(self, "Dataset inspection failed", str(exc))

    def start_local_import(self) -> None:
        source = self.path_edit.text().strip()
        if not source:
            QMessageBox.information(self, "Choose a dataset", "Select a dataset file first.")
            return
        source_path = Path(source).expanduser()
        if source_path.is_dir():
            QMessageBox.information(
                self, "Choose a dataset file",
                "Import local copy needs a file, not a folder. For an existing imported dataset, "
                "use Prepare training splits and select its records.jsonl file.",
            )
            return
        if not source_path.is_file():
            QMessageBox.warning(
                self, "Dataset file not found",
                f"The selected dataset file does not exist:\n{source_path}",
            )
            return
        output_root = self._settings.load_paths().dataset_cache
        self.preview.setPlainText("Local import queued. You can continue using Model Forge.")
        self._jobs.submit(
            f"Import local dataset: {Path(source).name}",
            lambda cancel, report: import_dataset(source, output_root, cancel, report),
        )

    def start_prepare(self) -> None:
        source = self.path_edit.text().strip()
        if not source:
            QMessageBox.information(self, "Choose a dataset", "Select an imported JSONL dataset first.")
            return
        source_path = Path(source).expanduser()
        if source_path.is_dir():
            QMessageBox.information(
                self, "Choose a dataset file",
                "Select the records.jsonl file inside the imported dataset folder, not the folder itself.",
            )
            return
        if not source_path.is_file():
            QMessageBox.warning(
                self, "Dataset file not found",
                f"The selected dataset file does not exist:\n{source_path}",
            )
            return
        if source_path.suffix.lower() not in {".jsonl", ".ndjson"}:
            QMessageBox.warning(
                self, "JSONL dataset required",
                "Training split preparation expects an imported .jsonl or .ndjson file.",
            )
            return
        output_root = self._settings.load_paths().dataset_cache / "prepared"
        train = self.train_ratio.value() / 100.0
        validation = self.validation_ratio.value() / 100.0
        test = self.test_ratio.value() / 100.0
        if abs(train + validation + test - 1.0) > 1e-8:
            QMessageBox.warning(self, "Invalid split ratios", "Training, validation and test percentages must add up to 100%.")
            return
        seed = self.split_seed.value()
        deduplicate = self.deduplicate.isChecked()
        self.preview.setPlainText("Dataset preparation queued with your selected split ratios and deduplication settings.")
        self._jobs.submit(
            f"Prepare dataset: {Path(source).name}",
            lambda cancel, report: _prepare_dataset_with_reuse(
                source, output_root, train, validation, test, seed, deduplicate,
                cancel, report,
            ),
        )

    def start_hub_import(self) -> None:
        dataset_id = self.hub_id.text().strip()
        if not dataset_id:
            QMessageBox.information(self, "Dataset ID required", "Enter a Hugging Face dataset ID.")
            return
        config = self.hub_config.text().strip() or None
        split = self.hub_split.text().strip() or "train"
        limit = self.hub_limit.value()
        output_root = self._settings.load_paths().dataset_cache
        self.preview.setPlainText("Hugging Face import queued. Streaming starts in the background.")
        self._jobs.submit(
            f"Import Hub dataset: {dataset_id} [{split}]",
            lambda cancel, report: import_hub_dataset(
                dataset_id, output_root, config, split, limit, cancel, report
            ),
        )

    def _open_split_file(self, split_name: str) -> None:
        button = self.split_buttons.get(split_name)
        path = button.property("split_path") if button is not None else None
        if path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _on_success(self, job_id: str, result: object) -> None:
        if isinstance(result, dict) and "split_paths" in result:
            if self._workspace:
                self._workspace.set_prepared_dataset(result)
            self.next_step_button.setText("Open Tokenizer Studio")
            self.next_step_button.show()
            counts = result["counts"]
            manifest_path = Path(result["manifest_path"])
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                manifest = {}
            total = sum(int(counts.get(name, 0)) for name in ("train", "validation", "test"))
            split_paths = result.get("split_paths", {})
            lines = [
                "Preparation complete",
                "Existing prepared dataset reused. Source hash and preparation settings match."
                if result.get("reused") else "",
                f"Dataset: {result['dataset_id']}",
                f"Records: {total:,} valid | {int(counts.get('invalid', 0)):,} invalid",
                f"Train: {int(counts['train']):,} | Validation: {int(counts['validation']):,} | Test: {int(counts['test']):,}",
                f"Duplicates removed: {int(result['duplicates_removed']):,}",
                f"Source records processed: {int(result.get('source_records', manifest.get('source_records', 0))):,}",
                f"Source: {manifest.get('source_path', 'Not recorded')}",
                f"Source SHA-256: {manifest.get('source_sha256', 'Not recorded')}",
                f"Licence metadata: {json.dumps(manifest.get('source_license'), ensure_ascii=False) if manifest.get('source_license') is not None else 'Not supplied'}",
                f"Split seed: {manifest.get('seed', 'Not recorded')} | Deduplication: {'enabled' if manifest.get('deduplication', {}).get('enabled') else 'disabled or not recorded'}",
            ]
            ratios = manifest.get("ratios", {})
            if ratios:
                lines.append(
                    "Split ratios: " + " / ".join(
                        f"{name} {float(ratios.get(name, 0)) * 100:g}%"
                        for name in ("train", "validation", "test")
                    )
                )
            split_manifest = manifest.get("splits", {})
            for split_name in ("train", "validation", "test"):
                split_info = split_manifest.get(split_name, {})
                lines.append(
                    f"{split_name.title()} SHA-256: {split_info.get('sha256', 'Not recorded')}"
                )
            lines.extend([
                f"Manifest: {manifest_path}",
                "",
                "The training split is the input for Tokenizer Studio. Split files are available below.",
            ])
            self.preview.setPlainText("\n".join(line for line in lines if line))
            invalid_info = manifest.get("invalid_file", {})
            for split_name, button in self.split_buttons.items():
                split_path = split_paths.get(split_name)
                if split_path is None and split_name == "invalid" and invalid_info.get("path"):
                    split_path = manifest_path.parent / invalid_info["path"]
                button.setProperty("split_path", str(split_path) if split_path else "")
                button.setEnabled(bool(split_path and Path(split_path).is_file()))
            self.navigation_requested.emit("Tokenizer Studio")
        elif hasattr(result, "manifest_path"):
            if self._workspace:
                self._workspace.set_dataset_import(result.output_path)
            self.next_step_button.hide()
            self.path_edit.setText(str(result.output_path))
            self.preview.setPlainText(
                f"Import complete\nDataset: {result.dataset_id}\nRows: {result.rows_written:,}\n"
                f"SHA-256: {result.sha256}\nRecords: {result.output_path}\nManifest: {result.manifest_path}"
            )
            self.preview.appendPlainText(
                "\nAutomatically preparing training splits using the settings above (80/10/10 by default)."
            )
            self.start_prepare()

    def _on_failure(self, job_id: str, details: str) -> None:
        self.preview.setPlainText(f"Background job failed\n\n{details}")
