"""Tokenizer Studio for training a vocabulary from a prepared training split."""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from PySide6.QtCore import Signal

from PySide6.QtWidgets import (
    QFileDialog, QFormLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QSpinBox, QPlainTextEdit, QVBoxLayout, QWidget,
)

from model_forge.core.jobs import JobManager
from model_forge.core.settings import SettingsStore
from model_forge.app.workspace_state import WorkspaceState
from model_forge.models.tokenizer import train_bpe_tokenizer
from model_forge.models.token_stream import load_tokenizer_manifest, prepare_token_stream


class TokenizerPage(QWidget):
    navigation_requested = Signal(str)

    def __init__(self, jobs: JobManager, settings: SettingsStore | None = None, workspace: WorkspaceState | None = None) -> None:
        super().__init__()
        self._jobs = jobs
        self._settings = settings or SettingsStore()
        self._workspace = workspace
        self._tokenizer_job_id: str | None = None
        self._stream_job_id: str | None = None
        self._stream_source_path: str | None = None
        self._manual_source = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(10)
        heading = QLabel("Tokenizer Studio")
        heading.setStyleSheet("font-size: 22px; font-weight: 600;")
        intro = QLabel(
            "Train the tokenizer from the training split only. Then prepare packed token "
            "streams for the training and validation splits using that same tokenizer."
        )
        intro.setWordWrap(True)
        form = QFormLayout()
        if workspace and workspace.has("train_split_path"):
            initial_split = workspace.train_split_path
            if (workspace.has("train_token_stream_path") and workspace.has("validation_split_path")
                    and not workspace.has("validation_token_stream_path")):
                initial_split = workspace.validation_split_path
        else:
            initial_split = ""
        self._auto_source_path = initial_split
        self.source = QLabel(initial_split or "No training split selected")
        browse = QPushButton("Choose JSONL split")
        browse.clicked.connect(self.browse)
        self.use_train_button = QPushButton("Use training split")
        self.use_validation_button = QPushButton("Use validation split")
        self.use_train_button.clicked.connect(lambda: self.use_workspace_split("train"))
        self.use_validation_button.clicked.connect(lambda: self.use_workspace_split("validation"))
        source_row = QHBoxLayout()
        source_row.addWidget(self.source, 1)
        source_row.addWidget(self.use_train_button)
        source_row.addWidget(self.use_validation_button)
        source_row.addWidget(browse)
        source_widget = QWidget()
        source_widget.setLayout(source_row)
        form.addRow("Token-stream source", source_widget)
        self.vocab = QSpinBox()
        self.vocab.setRange(512, 262144)
        self.vocab.setSingleStep(512)
        self.vocab.setValue(8192)
        self.frequency = QSpinBox()
        self.frequency.setRange(1, 100)
        self.frequency.setValue(2)
        form.addRow("Target vocabulary", self.vocab)
        form.addRow("Minimum token frequency", self.frequency)
        actions = QHBoxLayout()
        train = QPushButton("Train tokenizer")
        train.clicked.connect(self.start_training)
        prepare = QPushButton("Prepare packed token stream")
        prepare.clicked.connect(self.start_token_stream)
        actions.addWidget(train)
        actions.addWidget(prepare)
        self.next_step_button = QPushButton("Continue to Architecture Studio")
        self.next_step_button.hide()
        self.next_step_button.clicked.connect(self._open_next_step)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setPlaceholderText("Tokenizer training results will appear here.")
        layout.addWidget(heading)
        layout.addWidget(intro)
        layout.addLayout(form)
        layout.addLayout(actions)
        layout.addWidget(self.next_step_button)
        layout.addWidget(self.report, 1)
        self._jobs.job_succeeded.connect(self._on_success)
        self._jobs.job_failed.connect(self._on_failure)
        if self._workspace:
            self._workspace.changed.connect(self._sync_workspace_source)
            self._sync_workspace_source()

    def _sync_workspace_source(self) -> None:
        if not self._workspace:
            return
        self.use_train_button.setEnabled(self._workspace.has("train_split_path"))
        self.use_validation_button.setEnabled(self._workspace.has("validation_split_path"))
        if self._manual_source:
            return
        path = self._workspace.train_split_path if self._workspace.has("train_split_path") else ""
        if (self._workspace.has("train_token_stream_path") and self._workspace.has("validation_split_path")
                and not self._workspace.has("validation_token_stream_path")):
            path = self._workspace.validation_split_path
        self.source.setText(path or "No training split selected")
        self._auto_source_path = path

    def use_workspace_split(self, split: str) -> None:
        if not self._workspace or split not in {"train", "validation"}:
            return
        key = f"{split}_split_path"
        if not self._workspace.has(key):
            self.report.setPlainText(f"No prepared {split} split is available in the workspace.")
            return
        path = getattr(self._workspace, key)
        self.source.setText(path)
        self._auto_source_path = path
        self._manual_source = False
        self.report.setPlainText(f"Selected workspace {split} split:\n{path}")

    def _open_next_step(self) -> None:
        target = self.next_step_button.property("target_tab") or "Architecture Studio"
        self.navigation_requested.emit(str(target))

    def browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose dataset split", str(Path.home()),
            "JSONL datasets (*.jsonl *.ndjson)",
        )
        if path:
            resolved = str(Path(path).expanduser().resolve())
            self.source.setText(resolved)
            self._auto_source_path = ""
            self._manual_source = True

    def start_training(self) -> None:
        source = Path(self.source.text()).expanduser().resolve()
        if self.source.text() == "No training split selected" or not source.is_file():
            QMessageBox.information(self, "Choose training data", "Select an existing prepared JSONL split.")
            return
        if self._workspace and self._workspace.has("validation_split_path"):
            if source == Path(self._workspace.validation_split_path).resolve():
                QMessageBox.information(
                    self, "Training split required",
                    "The tokenizer must be trained from the training split, not validation data. "
                    "Choose Use training split, then prepare the validation token stream afterwards.",
                )
                return
        output_root = self._settings.load_paths().outputs / "tokenizers"
        vocab_size = self.vocab.value()
        min_frequency = self.frequency.value()
        self.report.setPlainText("Tokenizer training queued in the background.")
        self._tokenizer_job_id = self._jobs.submit(
            f"Train tokenizer: {source.name}",
            lambda cancel, report: train_bpe_tokenizer(
                source, output_root, vocab_size, min_frequency, cancel, report
            ),
        )

    def start_token_stream(self) -> None:
        source_text = self.source.text()
        source = Path(source_text).expanduser().resolve()
        if source_text == "No training split selected" or not source.is_file():
            QMessageBox.information(self, "Choose dataset split", "Select an existing prepared JSONL split.")
            return

        # Select the tokenizer file itself, rather than relying on a folder
        # picker whose returned directory can be ambiguous.
        latest = Path(self._workspace.tokenizer_path) if self._workspace and self._workspace.tokenizer_path else None
        if latest is not None and latest.is_file():
            tokenizer_path = latest.resolve()
        else:
            tokenizer_file, _ = QFileDialog.getOpenFileName(
                self,
                "Select the trained tokenizer.json",
                str(self._settings.load_paths().outputs / "tokenizers"),
                "Model Forge tokenizer (tokenizer.json)",
            )
            if not tokenizer_file:
                return
            tokenizer_path = Path(tokenizer_file).expanduser().resolve()
        if tokenizer_path.name.lower() != "tokenizer.json":
            self.report.setPlainText(
                "Tokenizer selection rejected. Select the tokenizer.json file itself.\n"
                f"Selected: {tokenizer_path}"
            )
            return
        tokenizer_root = tokenizer_path.parent
        manifest_path = tokenizer_root / "manifest.json"
        try:
            manifest = load_tokenizer_manifest(manifest_path)
        except (FileNotFoundError, ValueError, OSError) as exc:
            self.report.setPlainText(
                "Tokenizer validation failed before the job was started.\n"
                f"Directory: {tokenizer_root}\n"
                f"Tokenizer file: {tokenizer_path} (exists: {tokenizer_path.is_file()})\n"
                f"Manifest file: {manifest_path} (exists: {manifest_path.is_file()})\n"
                f"Reason: {exc}"
            )
            return

        output_root = self._settings.load_paths().outputs / "token_streams"
        output_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        output_path = output_root / f"{source.stem}-tokens-{stamp}.bin"
        self.report.setPlainText(
            "Tokenizer verified. Token stream preparation queued.\n"
            f"Dataset split: {source}\n"
            f"Tokenizer directory: {tokenizer_root}\n"
            f"Vocabulary: {manifest['actual_vocab_size']:,}\n"
            f"Output: {output_path}"
        )
        self._stream_source_path = str(source)
        self._stream_job_id = self._jobs.submit(
            f"Prepare token stream: {source.name}",
            lambda cancel, report: prepare_token_stream(
                source, tokenizer_root, output_path, cancel, report
            ),
        )

    def _on_success(self, job_id: str, result: object) -> None:
        if not isinstance(result, dict):
            return
        if job_id == self._tokenizer_job_id and "tokenizer_path" in result:
            if self._workspace:
                self._workspace.set_tokenizer(result["tokenizer_path"], result["manifest_path"])
            self.next_step_button.setText("Open Architecture Studio")
            self.next_step_button.setProperty("target_tab", "Architecture Studio")
            self.next_step_button.show()
            self.report.setPlainText(
                f"Tokenizer training complete\nVocabulary: {result['vocab_size']:,}\n"
                f"Tokenizer: {result['tokenizer_path']}\nManifest: {result['manifest_path']}"
            )
            self._tokenizer_job_id = None
            self.navigation_requested.emit("Architecture Studio")
        elif job_id == self._stream_job_id and "token_stream" in result:
            source_path = self._stream_source_path or self.source.text()
            if self._workspace and source_path != "No training split selected":
                self._workspace.set_token_stream(source_path, result)
            self._stream_job_id = None
            self._stream_source_path = None
            if self._workspace and self._workspace.has("validation_split_path") and not self._workspace.has("validation_token_stream_path"):
                self.use_workspace_split("validation")
                self.next_step_button.setText("Prepare validation token stream")
                self.next_step_button.setProperty("target_tab", "Tokenizer Studio")
                self.next_step_button.show()
                self.report.setPlainText(
                    f"Token stream ready\nTokens: {result['token_count']:,}\n"
                    f"Vocabulary: {result['vocab_size']:,}\nStream: {result['token_stream']}\n"
                    "Next: prepare the validation token stream using the same tokenizer."
                )
                return
            if self._workspace and self._workspace.has("train_split_path") and not self._workspace.has("train_token_stream_path"):
                self.use_workspace_split("train")
                self.next_step_button.setText("Prepare training token stream")
                self.next_step_button.setProperty("target_tab", "Tokenizer Studio")
                self.next_step_button.show()
                self.report.setPlainText("Validation stream ready. Prepare the training token stream next.")
                return
            self.next_step_button.setText("Open Training Studio")
            self.next_step_button.setProperty("target_tab", "Training Studio")
            self.next_step_button.show()
            self.report.setPlainText(
                f"Token stream ready\nTokens: {result['token_count']:,}\n"
                f"Vocabulary: {result['vocab_size']:,}\n"
                f"Stream: {result['token_stream']}\nMetadata: {result['metadata_path']}"
            )
            self.navigation_requested.emit("Training Studio")

    def _on_failure(self, job_id: str, details: str) -> None:
        if job_id in {self._tokenizer_job_id, self._stream_job_id}:
            self.report.setPlainText(f"Tokenizer workflow failed\n\n{details}")
            if job_id == self._tokenizer_job_id:
                self._tokenizer_job_id = None
            if job_id == self._stream_job_id:
                self._stream_job_id = None
                self._stream_source_path = None
