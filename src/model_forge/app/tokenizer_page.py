"""Tokenizer Studio for training a vocabulary from a prepared training split."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtWidgets import (
    QFileDialog, QFormLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QSpinBox, QPlainTextEdit, QVBoxLayout, QWidget,
)

from model_forge.core.jobs import JobManager
from model_forge.core.settings import SettingsStore
from model_forge.models.tokenizer import train_bpe_tokenizer
from model_forge.models.token_stream import prepare_token_stream


class TokenizerPage(QWidget):
    def __init__(self, jobs: JobManager, settings: SettingsStore | None = None) -> None:
        super().__init__()
        self._jobs = jobs
        self._settings = settings or SettingsStore()
        self._tokenizer_job_id: str | None = None
        self._stream_job_id: str | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(10)
        heading = QLabel("Tokenizer Studio")
        heading.setStyleSheet("font-size: 22px; font-weight: 600;")
        intro = QLabel(
            "Train a byte-level BPE tokenizer from a prepared training split. "
            "The resulting vocabulary size must be used by the model configuration."
        )
        intro.setWordWrap(True)
        form = QFormLayout()
        self.source = QLabel("No training split selected")
        browse = QPushButton("Choose train.jsonl")
        browse.clicked.connect(self.browse)
        source_row = QHBoxLayout()
        source_row.addWidget(self.source, 1)
        source_row.addWidget(browse)
        source_widget = QWidget()
        source_widget.setLayout(source_row)
        form.addRow("Training data", source_widget)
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
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setPlaceholderText("Tokenizer training results will appear here.")
        layout.addWidget(heading)
        layout.addWidget(intro)
        layout.addLayout(form)
        layout.addLayout(actions)
        layout.addWidget(self.report, 1)
        self._jobs.job_succeeded.connect(self._on_success)
        self._jobs.job_failed.connect(self._on_failure)

    def browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose training split", str(Path.home()),
            "JSONL datasets (*.jsonl *.ndjson)",
        )
        if path:
            self.source.setText(path)

    def start_training(self) -> None:
        source = self.source.text()
        if source == "No training split selected":
            QMessageBox.information(self, "Choose training data", "Select a prepared train.jsonl split.")
            return
        output_root = self._settings.load_paths().outputs / "tokenizers"
        vocab_size = self.vocab.value()
        min_frequency = self.frequency.value()
        self.report.setPlainText("Tokenizer training queued in the background.")
        self._tokenizer_job_id = self._jobs.submit(
            f"Train tokenizer: {Path(source).name}",
            lambda cancel, report: train_bpe_tokenizer(
                source, output_root, vocab_size, min_frequency, cancel, report
            ),
        )

    def start_token_stream(self) -> None:
        source = self.source.text()
        if source == "No training split selected":
            QMessageBox.information(self, "Choose training data", "Select a prepared train.jsonl split.")
            return
        tokenizer_dir = QFileDialog.getExistingDirectory(
            self, "Choose trained tokenizer directory",
            str(self._settings.load_paths().outputs / "tokenizers"),
        )
        if not tokenizer_dir:
            return
        output_root = self._settings.load_paths().outputs / "token_streams"
        output_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output_path = output_root / f"{Path(source).stem}-tokens-{stamp}.bin"
        self.report.setPlainText("Token stream preparation queued in the background.")
        self._stream_job_id = self._jobs.submit(
            f"Prepare token stream: {Path(source).name}",
            lambda cancel, report: prepare_token_stream(
                source, tokenizer_dir, output_path, cancel, report
            ),
        )

    def _on_success(self, job_id: str, result: object) -> None:
        if not isinstance(result, dict):
            return
        if job_id == self._tokenizer_job_id and "tokenizer_path" in result:
            self.report.setPlainText(
                f"Tokenizer training complete\nVocabulary: {result['vocab_size']:,}\n"
                f"Tokenizer: {result['tokenizer_path']}\nManifest: {result['manifest_path']}"
            )
            self._tokenizer_job_id = None
        elif job_id == self._stream_job_id and "token_stream" in result:
            self.report.setPlainText(
                f"Token stream ready\nTokens: {result['token_count']:,}\n"
                f"Vocabulary: {result['vocab_size']:,}\n"
                f"Stream: {result['token_stream']}\nMetadata: {result['metadata_path']}"
            )
            self._stream_job_id = None

    def _on_failure(self, job_id: str, details: str) -> None:
        if job_id in {self._tokenizer_job_id, self._stream_job_id}:
            self.report.setPlainText(f"Tokenizer workflow failed\n\n{details}")
            if job_id == self._tokenizer_job_id:
                self._tokenizer_job_id = None
            if job_id == self._stream_job_id:
                self._stream_job_id = None
