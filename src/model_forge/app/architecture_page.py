"""Architecture Studio for safe, transparent model configuration."""
from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QSpinBox, QTextEdit, QVBoxLayout, QWidget,
)
from model_forge.models.config import ModelConfig, forge_001_config
from model_forge.models.token_stream import config_for_tokenizer
from model_forge.app.workspace_state import WorkspaceState
from pathlib import Path

from PySide6.QtCore import Signal


class ArchitecturePage(QWidget):
    navigation_requested = Signal(str)

    def __init__(self, workspace: WorkspaceState | None = None) -> None:
        super().__init__()
        self._workspace = workspace
        self._config = forge_001_config()
        self._tokenizer_sha256: str | None = None
        self._tokenizer_bound_vocab_size: int | None = None
        self._vocab_before_tokenizer: int | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(10)
        heading = QLabel("Architecture Studio")
        heading.setStyleSheet("font-size: 22px; font-weight: 600;")
        intro = QLabel(
            "Configure a decoder-only Transformer before allocating training memory. "
            "The Forge-001 preset is a small randomly initialised demonstrator, not a pretrained assistant."
        )
        intro.setWordWrap(True)
        form = QFormLayout()
        self.vocab = self._spin(256, 262144, 8192, 256)
        self.hidden = self._spin(64, 8192, 320, 32)
        self.layers = self._spin(1, 256, 6)
        self.heads = self._spin(1, 128, 5)
        self.kv_heads = self._spin(1, 128, 1)
        self.intermediate = self._spin(64, 32768, 896, 64)
        self.context = self._spin(128, 1048576, 2048, 128)
        self.dtype = QComboBox()
        self.dtype.addItems(["float32", "float16", "bfloat16"])
        for label, widget in [
            ("Vocabulary size", self.vocab), ("Hidden size", self.hidden),
            ("Transformer layers", self.layers), ("Attention heads", self.heads),
            ("Key/value heads (GQA)", self.kv_heads), ("SwiGLU intermediate size", self.intermediate),
            ("Maximum context length", self.context), ("Parameter dtype", self.dtype),
        ]:
            form.addRow(label, widget)
        actions = QHBoxLayout()
        validate = QPushButton("Validate configuration")
        validate.clicked.connect(self.update_estimate)
        save = QPushButton("Save config.json")
        save.clicked.connect(self.save_config)
        use_tokenizer = QPushButton("Choose tokenizer manifest")
        use_tokenizer.clicked.connect(self.apply_tokenizer_manifest)
        use_latest = QPushButton("Use latest tokenizer")
        use_latest.clicked.connect(self.apply_latest_tokenizer)
        actions.addWidget(validate)
        actions.addWidget(use_tokenizer)
        actions.addWidget(use_latest)
        actions.addWidget(save)
        for control in (self.vocab, self.hidden, self.layers, self.heads, self.kv_heads, self.intermediate, self.context):
            control.valueChanged.connect(self.update_estimate)
        self.dtype.currentTextChanged.connect(self.update_estimate)
        self.next_step_button = QPushButton("Open Tokenizer Studio")
        self.next_step_button.hide()
        self.next_step_button.clicked.connect(lambda: self.navigation_requested.emit("Tokenizer Studio"))
        self.report = QTextEdit()
        self.report.setReadOnly(True)
        self.report.setMinimumHeight(180)
        layout.addWidget(heading)
        layout.addWidget(intro)
        layout.addLayout(form)
        layout.addLayout(actions)
        layout.addWidget(self.next_step_button)
        layout.addWidget(self.report, 1)
        self.update_estimate()
        if self._workspace:
            self._workspace.changed.connect(self._sync_latest_tokenizer)
            self._sync_latest_tokenizer()

    @staticmethod
    def _spin(minimum: int, maximum: int, value: int, step: int = 1) -> QSpinBox:
        widget = QSpinBox()
        widget.setRange(minimum, maximum)
        widget.setSingleStep(step)
        widget.setValue(value)
        return widget

    def current_config(self) -> ModelConfig:
        return ModelConfig(
            vocab_size=self.vocab.value(),
            hidden_size=self.hidden.value(),
            num_hidden_layers=self.layers.value(),
            num_attention_heads=self.heads.value(),
            num_key_value_heads=self.kv_heads.value(),
            intermediate_size=self.intermediate.value(),
            max_position_embeddings=self.context.value(),
            dtype=self.dtype.currentText(),
            tokenizer_sha256=self._tokenizer_sha256,
        )

    def update_estimate(self) -> None:
        config = self.current_config()
        errors = config.validate()
        if errors:
            self.report.setPlainText("Configuration invalid:\n• " + "\n• ".join(errors))
            return
        estimate = config.resource_estimate()
        self.report.setPlainText(
            f"Forge decoder v1 | GQA | RoPE | RMSNorm | SwiGLU\n"
            f"Head dimension: {config.head_dim}\n"
            f"Parameters: {estimate['parameters']:,}\n"
            f"Model weights: {estimate['weights_gib']:.3f} GiB ({config.dtype})\n"
            f"Static full-training estimate: {estimate['full_training_static_gib']:.3f} GiB\n\n"
            "The training estimate includes weights, gradients, two FP32 Adam moments and an FP32 "
            "master copy for half-precision weights. It excludes activations, temporary workspaces, "
            "allocator fragmentation and data batches, so actual peak VRAM will be higher."
        )

    def _sync_latest_tokenizer(self) -> None:
        """Bind a newly trained workspace tokenizer without another manual step."""
        manifest = self._workspace.tokenizer_manifest_path if self._workspace else ""
        if not manifest or not Path(manifest).is_file():
            if self._tokenizer_sha256 is not None:
                if (
                    self._tokenizer_bound_vocab_size is not None
                    and self._vocab_before_tokenizer is not None
                    and self.vocab.value() == self._tokenizer_bound_vocab_size
                ):
                    self.vocab.setValue(self._vocab_before_tokenizer)
                self._tokenizer_sha256 = None
                self._tokenizer_bound_vocab_size = None
                self._vocab_before_tokenizer = None
                self.update_estimate()
                self.report.append("\\nWorkspace tokenizer cleared. Architecture vocabulary restored.")
            return
        try:
            updated = config_for_tokenizer(self.current_config(), manifest)
        except (OSError, ValueError, KeyError) as exc:
            self.report.setPlainText(f"Latest tokenizer could not be applied automatically: {exc}")
            return
        if updated.tokenizer_sha256 == self._tokenizer_sha256 and updated.vocab_size == self.vocab.value():
            return
        self._vocab_before_tokenizer = self.vocab.value()
        self._tokenizer_sha256 = updated.tokenizer_sha256
        self._tokenizer_bound_vocab_size = updated.vocab_size
        self.vocab.setValue(updated.vocab_size)
        self.update_estimate()
        self.report.append("\nLatest workspace tokenizer automatically bound to this architecture.")

    def apply_latest_tokenizer(self) -> None:
        path = self._workspace.tokenizer_manifest_path if self._workspace else ""
        if not path or not Path(path).is_file():
            QMessageBox.information(self, "No tokenizer available", "Train a tokenizer in Tokenizer Studio first.")
            return
        self._apply_manifest(path)

    def apply_tokenizer_manifest(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose tokenizer manifest", "", "Tokenizer manifest (manifest.json)"
        )
        if not path:
            return
        self._apply_manifest(path)

    def _apply_manifest(self, path: str) -> None:
        try:
            updated = config_for_tokenizer(self.current_config(), path)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Tokenizer not applied", str(exc))
            return
        self._vocab_before_tokenizer = self.vocab.value()
        self._tokenizer_sha256 = updated.tokenizer_sha256
        self._tokenizer_bound_vocab_size = updated.vocab_size
        self.vocab.setValue(updated.vocab_size)
        if self._workspace:
            self._workspace.set_tokenizer(Path(path).parent / "tokenizer.json", path)
        QMessageBox.information(
            self, "Tokenizer applied",
            f"Architecture vocabulary synchronised to {updated.vocab_size:,} tokens."
        )

    def save_config(self) -> None:
        config = self.current_config()
        errors = config.validate()
        if errors:
            QMessageBox.warning(self, "Invalid architecture", "\n".join(errors))
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save model configuration", "config.json", "JSON (*.json)")
        if path:
            try:
                config.save(path)
                if self._workspace:
                    self._workspace.set_config(path)
                self.next_step_button.show()
                QMessageBox.information(self, "Configuration saved", f"Saved {path}")
                self.navigation_requested.emit("Tokenizer Studio")
            except OSError as exc:
                QMessageBox.warning(self, "Save failed", str(exc))
