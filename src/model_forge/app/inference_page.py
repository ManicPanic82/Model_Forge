"""Native checkpoint inference studio."""
from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from model_forge.core.jobs import JobManager


class InferencePage(QWidget):
    """Load a verified native bundle and generate text in background jobs."""

    def __init__(self, job_manager: JobManager) -> None:
        super().__init__()
        self.job_manager = job_manager
        self.loaded: dict[str, Any] | None = None
        self._load_job_id: str | None = None
        self._generate_job_id: str | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 22)
        layout.setSpacing(12)

        heading = QLabel("Native Inference Studio")
        heading.setStyleSheet("font-size: 22px; font-weight: 600;")
        layout.addWidget(heading)
        intro = QLabel(
            "Load a hash-verified Model Forge checkpoint bundle and generate text locally. "
            "This runtime currently supports Forge decoder v1 bundles only."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        bundle_row = QHBoxLayout()
        self.bundle_path = QLineEdit()
        self.bundle_path.setPlaceholderText("Select a *-forge-checkpoint bundle folder")
        self.browse_button = QPushButton("Browse…")
        self.browse_button.clicked.connect(self._browse_bundle)
        bundle_row.addWidget(self.bundle_path, 1)
        bundle_row.addWidget(self.browse_button)
        layout.addLayout(bundle_row)

        controls = QHBoxLayout()
        self.device = QComboBox()
        self.device.addItem("CPU", "cpu")
        self.device.addItem("CUDA", "cuda")
        self.device.currentIndexChanged.connect(self._invalidate_loaded_model)
        self.bundle_path.textChanged.connect(self._invalidate_loaded_model)
        self.load_button = QPushButton("Verify and load bundle")
        self.load_button.clicked.connect(self._load_bundle)
        controls.addWidget(QLabel("Device"))
        controls.addWidget(self.device)
        controls.addStretch(1)
        controls.addWidget(self.load_button)
        layout.addLayout(controls)

        self.model_status = QLabel("No model loaded.")
        self.model_status.setStyleSheet("color: palette(mid);")
        layout.addWidget(self.model_status)

        form = QFormLayout()
        self.max_tokens = QSpinBox()
        self.max_tokens.setRange(1, 8192)
        self.max_tokens.setValue(128)
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(0.0, 5.0)
        self.temperature.setSingleStep(0.1)
        self.temperature.setValue(0.8)
        self.temperature.setToolTip("Set to 0 for greedy decoding.")
        self.top_p = QDoubleSpinBox()
        self.top_p.setRange(0.01, 1.0)
        self.top_p.setSingleStep(0.05)
        self.top_p.setValue(0.9)
        form.addRow("Maximum new tokens", self.max_tokens)
        form.addRow("Temperature (0 = greedy)", self.temperature)
        form.addRow("Top-p", self.top_p)
        layout.addLayout(form)

        layout.addWidget(QLabel("Prompt"))
        self.prompt = QPlainTextEdit()
        self.prompt.setPlaceholderText("Enter a prompt for your model…")
        self.prompt.setMaximumHeight(130)
        layout.addWidget(self.prompt)

        actions = QHBoxLayout()
        self.generate_button = QPushButton("Generate")
        self.generate_button.setEnabled(False)
        self.generate_button.clicked.connect(self._generate)
        self.cancel_button = QPushButton("Cancel job")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._cancel)
        actions.addWidget(self.generate_button)
        actions.addWidget(self.cancel_button)
        actions.addStretch(1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        actions.addWidget(self.progress, 1)
        layout.addLayout(actions)

        layout.addWidget(QLabel("Generated response"))
        self.response = QPlainTextEdit()
        self.response.setReadOnly(True)
        layout.addWidget(self.response, 1)

        self.status = QLabel("Ready.")
        self.status.setStyleSheet("color: palette(mid);")
        layout.addWidget(self.status)

        self.job_manager.job_progress.connect(self._on_progress)
        self.job_manager.job_succeeded.connect(self._on_succeeded)
        self.job_manager.job_failed.connect(self._on_failed)
        self.job_manager.job_cancelled.connect(self._on_cancelled)

    def _invalidate_loaded_model(self, *_args: Any) -> None:
        if self.loaded is not None:
            self.loaded = None
            self.generate_button.setEnabled(False)
            self.model_status.setText("Model selection changed. Load the selected bundle again.")

    def _browse_bundle(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select Model Forge checkpoint bundle")
        if path:
            self.bundle_path.setText(path)
            self.loaded = None
            self.generate_button.setEnabled(False)
            self.model_status.setText("Bundle selection changed. Load it before generating.")

    def _load_bundle(self) -> None:
        path = self.bundle_path.text().strip()
        if not path:
            self.status.setText("Choose a Model Forge checkpoint bundle first.")
            return
        device = self.device.currentData()
        self.loaded = None
        self.generate_button.setEnabled(False)
        self.load_button.setEnabled(False)
        self.browse_button.setEnabled(False)
        self.bundle_path.setEnabled(False)
        self.device.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress.setValue(0)
        self.model_status.setText("Verifying bundle integrity and loading model…")
        self.status.setText("Loading model in a background job.")

        def operation(cancel_event, report):
            from model_forge.inference import load_forge_bundle

            if cancel_event.is_set():
                raise InterruptedError("Model loading cancelled.")
            report(10, "Verifying bundle and loading checkpoint…")
            loaded = load_forge_bundle(path, device=device)
            report(100, "Model loaded and ready.")
            return loaded

        self._load_job_id = self.job_manager.submit("Load native model", operation)

    def _generate(self) -> None:
        if self.loaded is None:
            self.status.setText("Load a model before generating.")
            return
        prompt = self.prompt.toPlainText()
        if not prompt.strip():
            self.status.setText("Enter a prompt before generating.")
            return
        loaded = self.loaded
        max_tokens = self.max_tokens.value()
        temperature = self.temperature.value()
        top_p = self.top_p.value()
        self.generate_button.setEnabled(False)
        self.load_button.setEnabled(False)
        self.browse_button.setEnabled(False)
        self.bundle_path.setEnabled(False)
        self.device.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.response.clear()
        self.progress.setValue(0)
        self.status.setText("Generating…")

        def operation(cancel_event, report):
            from model_forge.inference import generate

            emitted = 0

            def on_token(_token_id: int, decoded: str) -> None:
                nonlocal emitted
                emitted += 1
                report(min(99, int(emitted * 100 / max_tokens)), decoded)

            return generate(
                loaded,
                prompt,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                cancel_event=cancel_event,
                on_token=on_token,
            )

        self._generate_job_id = self.job_manager.submit("Generate text", operation)

    def _cancel(self) -> None:
        job_id = self._generate_job_id or self._load_job_id
        if job_id and self.job_manager.cancel(job_id):
            self.status.setText("Cancellation requested…")

    def _on_progress(self, job_id: str, percent: int, message: str) -> None:
        if job_id not in {self._load_job_id, self._generate_job_id}:
            return
        self.progress.setValue(percent)
        if job_id == self._generate_job_id:
            self.response.setPlainText(message)
        elif message:
            self.model_status.setText(message)

    def _on_succeeded(self, job_id: str, result: Any) -> None:
        if job_id == self._load_job_id:
            self.loaded = result
            config = result["config"]
            self.model_status.setText(
                f"Loaded {config.architecture} • {config.parameter_count():,} parameters • "
                f"{result['device']} • checkpoint step {result['checkpoint_step']}"
            )
            self.generate_button.setEnabled(True)
            self.load_button.setEnabled(True)
            self.browse_button.setEnabled(True)
            self.bundle_path.setEnabled(True)
            self.device.setEnabled(True)
            self.cancel_button.setEnabled(False)
            self.progress.setValue(100)
            self.status.setText("Model ready.")
        elif job_id == self._generate_job_id:
            self.response.setPlainText(result["text"])
            self.generate_button.setEnabled(self.loaded is not None)
            self.load_button.setEnabled(True)
            self.browse_button.setEnabled(True)
            self.bundle_path.setEnabled(True)
            self.device.setEnabled(True)
            self.cancel_button.setEnabled(False)
            self.progress.setValue(100)
            self.status.setText(
                f"Generated {result['generated_tokens']} tokens • {result['status']}."
            )
        self._clear_job(job_id)

    def _on_failed(self, job_id: str, details: str) -> None:
        if job_id not in {self._load_job_id, self._generate_job_id}:
            return
        message = details.strip().splitlines()[-1] if details.strip() else "Job failed."
        self.status.setText(message)
        if job_id == self._load_job_id:
            self.model_status.setText("Model failed to load. Check the bundle and error details.")
        self._restore_controls()
        self._clear_job(job_id)

    def _on_cancelled(self, job_id: str) -> None:
        if job_id not in {self._load_job_id, self._generate_job_id}:
            return
        self.status.setText("Job cancelled.")
        self._restore_controls()
        self._clear_job(job_id)

    def _restore_controls(self) -> None:
        self.load_button.setEnabled(True)
        self.browse_button.setEnabled(True)
        self.bundle_path.setEnabled(True)
        self.device.setEnabled(True)
        self.generate_button.setEnabled(self.loaded is not None)
        self.cancel_button.setEnabled(False)

    def _clear_job(self, job_id: str) -> None:
        if self._load_job_id == job_id:
            self._load_job_id = None
        if self._generate_job_id == job_id:
            self._generate_job_id = None
