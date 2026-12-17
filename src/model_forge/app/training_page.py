"""Training Studio for reproducible Forge scratch-training runs."""
from __future__ import annotations

from pathlib import Path
import subprocess

from PySide6.QtWidgets import (
    QFileDialog, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QPlainTextEdit, QSpinBox, QVBoxLayout, QWidget, QLineEdit, QCheckBox,
    QProgressBar, QToolButton,
)

from model_forge.core.jobs import JobManager
from model_forge.app.workspace_state import WorkspaceState
from model_forge.core.settings import SettingsStore


def _execute_training(
    config_path: str,
    token_stream_path: str,
    output_dir: str,
    max_steps: int,
    batch_size: int,
    sequence_length: int,
    accumulation: int,
    learning_rate: float,
    device_choice: str,
    validation_stream_path: str,
    resume_checkpoint: str,
    precision_choice: str,
    activation_checkpointing: bool,
    run_preflight: bool,
    cancel_event,
    report,
):
    """Worker-thread entry point; imports the optional training stack lazily."""
    import json
    import torch

    from model_forge.models.config import ModelConfig
    from model_forge.models.decoder import ForgeDecoderForCausalLM
    from model_forge.models.token_stream import load_token_stream
    from model_forge.training.scratch import ScratchTrainingConfig, train_scratch_model
    from model_forge.training.preflight import run_scratch_preflight

    config = ModelConfig.load(config_path)
    stream_path = Path(token_stream_path).expanduser().resolve()
    metadata_path = stream_path.with_suffix(stream_path.suffix + ".json")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Token stream metadata is missing: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not config.tokenizer_sha256:
        raise ValueError(
            "Model config is not bound to a tokenizer. Apply the tokenizer manifest in "
            "Architecture Studio and save config.json."
        )
    if metadata.get("tokenizer_sha256") != config.tokenizer_sha256:
        raise ValueError("Token stream tokenizer fingerprint does not match the model config.")
    if metadata.get("vocab_size") != config.vocab_size:
        raise ValueError(
            f"Token stream vocabulary ({metadata.get('vocab_size')}) does not match "
            f"model vocabulary ({config.vocab_size}). Apply the tokenizer manifest in "
            "Architecture Studio and save the configuration again."
        )
    if sequence_length > config.max_position_embeddings:
        raise ValueError("Training sequence length exceeds the model context length.")
    tokens = load_token_stream(stream_path)
    validation_tokens = None
    validation_metadata = None
    if validation_stream_path:
        validation_path = Path(validation_stream_path).expanduser().resolve()
        validation_metadata_path = validation_path.with_suffix(validation_path.suffix + ".json")
        if not validation_metadata_path.is_file():
            raise FileNotFoundError(f"Validation token metadata is missing: {validation_metadata_path}")
        validation_metadata = json.loads(validation_metadata_path.read_text(encoding="utf-8"))
        if validation_metadata.get("tokenizer_sha256") != config.tokenizer_sha256:
            raise ValueError("Validation token stream tokenizer fingerprint does not match the model config.")
        if validation_metadata.get("vocab_size") != config.vocab_size:
            raise ValueError("Validation token stream vocabulary does not match the model vocabulary.")
        validation_tokens = load_token_stream(validation_path)
    if tokens.numel() and (int(tokens.min()) < 0 or int(tokens.max()) >= config.vocab_size):
        raise ValueError("Token stream contains IDs outside the model vocabulary.")
    if validation_tokens is not None and validation_tokens.numel() and (
        int(validation_tokens.min()) < 0 or int(validation_tokens.max()) >= config.vocab_size
    ):
        raise ValueError("Validation token stream contains IDs outside the model vocabulary.")

    if device_choice == "CUDA":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was selected, but PyTorch cannot access a CUDA device.")
        device = torch.device("cuda:0")
    elif device_choice == "Auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cpu")

    device_name = "CPU"
    free_memory_gib = None
    if device.type == "cuda":
        device_name = torch.cuda.get_device_name(device)
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        free_memory_gib = free_bytes / (1024 ** 3)
        static_bytes = config.resource_estimate()["full_training_static_bytes"]
        required_with_reserve = static_bytes * 1.35
        if required_with_reserve > free_bytes:
            raise RuntimeError(
                f"Insufficient free VRAM on {device_name}: {free_memory_gib:.2f} GiB free, "
                f"approximately {required_with_reserve / (1024 ** 3):.2f} GiB required "
                "for static training state plus a safety reserve. Activations and workspaces "
                "can require additional memory; reduce the model or use CPU."
            )

    training_config = ScratchTrainingConfig(
        max_steps=max_steps,
        batch_size=batch_size,
        sequence_length=sequence_length,
        gradient_accumulation_steps=accumulation,
        learning_rate=learning_rate,
        precision=precision_choice.lower(),
        activation_checkpointing=activation_checkpointing,
    )
    preflight_result = None
    if run_preflight:
        from dataclasses import replace

        report(0, "Running disposable one-step training preflight...")
        candidates = [training_config]
        if not training_config.activation_checkpointing:
            candidates.append(replace(training_config, activation_checkpointing=True))
        for candidate_batch in range(training_config.batch_size - 1, 0, -1):
            candidates.append(replace(
                training_config,
                batch_size=candidate_batch,
                activation_checkpointing=True,
            ))
        seen = set()
        last_preflight_error = None
        for candidate in candidates:
            key = (candidate.batch_size, candidate.activation_checkpointing)
            if key in seen:
                continue
            seen.add(key)
            try:
                preflight_result = run_scratch_preflight(config, candidate, str(device))
                if candidate != training_config:
                    training_config = candidate
                    report(0, "PREFLIGHT_CONFIG " + json.dumps({
                        "config_path": config_path,
                        "batch_size": candidate.batch_size,
                        "sequence_length": candidate.sequence_length,
                        "precision": candidate.precision,
                        "activation_checkpointing": candidate.activation_checkpointing,
                    }, sort_keys=True))
                    report(
                        0,
                        f"Preflight selected a safer fallback: batch {candidate.batch_size}, "
                        f"activation checkpointing {'ON' if candidate.activation_checkpointing else 'OFF'}.",
                    )
                break
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower() and "preflight" not in str(exc).lower():
                    raise
                last_preflight_error = exc
                report(
                    0,
                    f"Preflight rejected batch {candidate.batch_size} / checkpointing "
                    f"{'ON' if candidate.activation_checkpointing else 'OFF'}: {exc}",
                )
        else:
            raise RuntimeError(
                "No tested fallback configuration passed the runtime preflight. "
                + str(last_preflight_error or "No viable candidate remained.")
            )
        report(0, "Preflight passed: " + preflight_result.get("rationale", ""))

    # Reset RNG after the disposable preflight to preserve reproducible model initialisation.
    torch.manual_seed(training_config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(training_config.seed)
    model = ForgeDecoderForCausalLM(config)
    run_metadata = {
        "training_dataset_sha256": metadata.get("dataset_sha256"),
        "tokenizer_sha256": metadata.get("tokenizer_sha256"),
        "validation_dataset_sha256": (
            validation_metadata.get("dataset_sha256") if validation_metadata else None
        ),
    }

    def on_progress(step: int, metrics: dict) -> None:
        # Emit every completed step so the Live Timeline receives real, evenly
        # sampled telemetry rather than sparse UI-only progress snapshots.
        percent = int(step * 100 / max_steps)
        payload = {"step": step, "total_steps": max_steps, **metrics}
        report(percent, "METRICS " + json.dumps(payload, sort_keys=True))

    result = train_scratch_model(
        model, tokens, output_dir, training_config,
        validation_tokens=validation_tokens, device=device,
        resume_from=resume_checkpoint or None,
        cancel_event=cancel_event, progress=on_progress,
        run_metadata=run_metadata,
    )
    result["device"] = str(device)
    result["device_name"] = device_name
    if preflight_result is not None:
        result["preflight"] = preflight_result
    if free_memory_gib is not None:
        result["free_memory_gib_at_start"] = round(free_memory_gib, 3)
    return result


class TrainingPage(QWidget):
    """A small guided UI for launching and cancelling scratch-training jobs."""

    def __init__(self, jobs: JobManager, workspace: WorkspaceState | None = None) -> None:
        super().__init__()
        self._jobs = jobs
        self._workspace = workspace
        self._settings = SettingsStore()
        self._job_id: str | None = None
        self._preflight_blocked = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(10)

        heading = QLabel("Training Studio")
        heading.setStyleSheet("font-size: 22px; font-weight: 600;")
        intro = QLabel(
            "Train the Forge decoder from a prepared token stream. Training runs in a "
            "background job and records metrics and resumable checkpoints."
        )
        intro.setWordWrap(True)
        form = QFormLayout()

        config_value = workspace.config_path if workspace and workspace.has("config_path") else ""
        token_value = workspace.train_token_stream_path if workspace and workspace.has("train_token_stream_path") else ""
        validation_value = workspace.validation_token_stream_path if workspace and workspace.has("validation_token_stream_path") else ""
        self.config_path = QLineEdit(config_value)
        self.config_path.setPlaceholderText("No model config selected")
        self.token_path = QLineEdit(token_value)
        self.token_path.setPlaceholderText("No token stream selected")
        self.validation_path = QLineEdit(validation_value)
        self.validation_path.setPlaceholderText("Optional validation token stream")
        self.resume_path = QLineEdit("")
        self.output_path = QLineEdit(str(self._next_run_directory()))
        form.addRow("Architecture config", self._browse_row(self.config_path, "config"))
        form.addRow("Packed training tokens", self._browse_row(self.token_path, "tokens"))
        form.addRow("Packed validation tokens (optional)", self._browse_row(self.validation_path, "validation"))
        form.addRow("Resume checkpoint (optional)", self._browse_row(self.resume_path, "checkpoint"))
        form.addRow("Run output folder", self._browse_row(self.output_path, "output"))

        self.steps = QSpinBox()
        self.steps.setRange(1, 1_000_000)
        self.steps.setValue(100)
        self.batch = QSpinBox()
        self.batch.setRange(1, 256)
        self.batch.setValue(2)
        self.sequence = QSpinBox()
        self.sequence.setRange(2, 8192)
        self.sequence.setValue(128)
        self.accumulation = QSpinBox()
        self.accumulation.setRange(1, 128)
        self.accumulation.setValue(1)
        self.learning_rate = QDoubleSpinBox()
        self.learning_rate.setDecimals(6)
        self.learning_rate.setRange(0.000001, 1.0)
        self.learning_rate.setSingleStep(0.0001)
        self.learning_rate.setValue(0.0003)
        self.device = QComboBox()
        self.device.addItems(["Auto", "CUDA", "CPU"])
        self.precision = QComboBox()
        self.precision.addItems(["FP32 (safe)", "FP16 (CUDA)", "BF16 (CUDA)"])
        self.activation_checkpointing = QCheckBox("Recompute decoder blocks to reduce activation memory")
        self.preflight = QCheckBox("Run a disposable forward/backward/optimizer preflight before training")
        self.preflight.setChecked(True)
        for label, control in [
            ("Training steps", self.steps), ("Batch size", self.batch),
            ("Sequence length", self.sequence), ("Device", self.device),
        ]:
            form.addRow(label, control)
        advanced_form = QFormLayout()
        for label, control in [
            ("Gradient accumulation", self.accumulation),
            ("Learning rate", self.learning_rate), ("Precision", self.precision),
            ("Memory optimisation", self.activation_checkpointing),
            ("Safety check", self.preflight),
        ]:
            advanced_form.addRow(label, control)
        self.advanced_toggle = QToolButton()
        self.advanced_toggle.setText("Advanced optimisation settings")
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.setChecked(False)
        self.advanced_widget = QWidget()
        self.advanced_widget.setLayout(advanced_form)
        self.advanced_widget.hide()
        self.advanced_toggle.toggled.connect(self.advanced_widget.setVisible)
        self.advanced_toggle.toggled.connect(
            lambda expanded: self.advanced_toggle.setText(
                "Advanced optimisation settings  ▲" if expanded
                else "Advanced optimisation settings  ▼"
            )
        )

        self.preflight_summary = QLabel("Preflight: choose a model config to inspect its resource requirements.")
        self.preflight_summary.setWordWrap(True)
        self.preflight_summary.setStyleSheet("QLabel { padding: 9px; border: 1px solid palette(mid); border-radius: 5px; }")
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        actions = QHBoxLayout()
        self.start_button = QPushButton("Start training")
        self.start_button.clicked.connect(self.start_training)
        self.cancel_button = QPushButton("Cancel run")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_training)
        actions.addWidget(self.start_button)
        actions.addWidget(self.cancel_button)

        self.details_toggle = QToolButton()
        self.details_toggle.setText("Show diagnostic details")
        self.details_toggle.setCheckable(True)
        self.details_toggle.setChecked(False)
        self.failure_details = QPlainTextEdit()
        self.failure_details.setReadOnly(True)
        self.failure_details.setMaximumHeight(150)
        self.failure_details.hide()
        self.details_toggle.toggled.connect(self.failure_details.setVisible)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setPlaceholderText("Training events, loss and checkpoint details will appear here.")
        layout.addWidget(heading)
        layout.addWidget(intro)
        layout.addLayout(form)
        layout.addWidget(self.advanced_toggle)
        layout.addWidget(self.advanced_widget)
        layout.addWidget(self.preflight_summary)
        layout.addWidget(self.progress)
        layout.addLayout(actions)
        layout.addWidget(self.details_toggle)
        layout.addWidget(self.failure_details)
        layout.addWidget(self.report, 1)

        self._jobs.job_progress.connect(self._on_progress)
        self._jobs.job_succeeded.connect(self._on_success)
        self._jobs.job_failed.connect(self._on_failure)
        self._jobs.job_cancelled.connect(self._on_cancelled)
        self.config_path.textChanged.connect(self._refresh_preflight)
        self.device.currentTextChanged.connect(self._refresh_preflight)
        self.precision.currentTextChanged.connect(self._refresh_preflight)
        self.sequence.valueChanged.connect(self._refresh_preflight)
        self.batch.valueChanged.connect(self._refresh_preflight)
        self.output_path.textChanged.connect(self._refresh_preflight)
        self.resume_path.textChanged.connect(self._refresh_preflight)
        self._refresh_preflight()
        self._workspace_autofill = {
            "config_path": self.config_path.text(),
            "token_path": self.token_path.text(),
            "validation_path": self.validation_path.text(),
        }
        if self._workspace:
            self._workspace.changed.connect(self._sync_workspace_artifacts)
            self._sync_workspace_artifacts()

    def _next_run_directory(self) -> Path:
        outputs = self._settings.load_paths().outputs / "runs"
        outputs.mkdir(parents=True, exist_ok=True)
        index = 1
        while (outputs / f"Forge-{index:03d}").exists():
            index += 1
        return outputs / f"Forge-{index:03d}"

    def _refresh_preflight(self, *_args) -> None:
        """Show static resource requirements and a best-effort free-VRAM check."""
        from model_forge.models.config import ModelConfig

        output_dir = Path(self.output_path.text()).expanduser() if self.output_path.text().strip() else None
        has_existing_run = bool(
            output_dir and output_dir.is_dir()
            and any((output_dir / name).is_file() for name in ("latest_checkpoint.pt", "metrics.jsonl"))
        )
        if has_existing_run and not self.resume_path.text().strip():
            self.preflight_summary.setText(
                f"Preflight blocked: {output_dir} already contains training state. "
                "Choose a new run folder or select its checkpoint in Resume checkpoint."
            )
            self._preflight_blocked = True
            self.start_button.setEnabled(False)
            return
        config_path = Path(self.config_path.text()).expanduser() if self.config_path.text().strip() else None
        if config_path is None or not config_path.is_file():
            self.preflight_summary.setText("Preflight: choose an existing model config to inspect its resource requirements.")
            self._preflight_blocked = False
            self.start_button.setEnabled(self._job_id is None)
            return
        try:
            config = ModelConfig.load(config_path)
            estimate = config.resource_estimate()
        except (OSError, ValueError, TypeError) as exc:
            self.preflight_summary.setText(f"Preflight blocked: {exc}")
            self._preflight_blocked = True
            self.start_button.setEnabled(False)
            return

        selected_device = self.device.currentText()
        selected_precision = self.precision.currentText().split(" ", 1)[0].lower()
        is_cpu = selected_device == "CPU"
        if is_cpu and selected_precision != "fp32":
            self.preflight_summary.setText(
                f"Preflight blocked: {selected_precision.upper()} is only supported on CUDA. "
                f"Model: {estimate['parameters']:,} parameters | static training estimate "
                f"{estimate['full_training_static_gib']:.3f} GiB."
            )
            self._preflight_blocked = True
            self.start_button.setEnabled(False)
            return

        device_text = "CPU" if is_cpu else "CUDA (GPU 0)" if selected_device == "CUDA" else "Auto (CUDA if available)"
        free_gib = None
        gpu_name = None
        compute_capability = None
        if not is_cpu:
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=name,memory.free,compute_cap", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=2, check=False,
                )
                if result.returncode == 0 and result.stdout.strip():
                    first = result.stdout.strip().splitlines()[0].split(",")
                    gpu_name = first[0].strip()
                    free_gib = float(first[1].strip()) / 1024
                    compute_capability = tuple(int(part) for part in first[2].strip().split(".", 1))
            except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                pass
        if compute_capability is not None:
            if selected_precision == "fp16" and compute_capability < (7, 0):
                self.preflight_summary.setText(
                    f"Preflight blocked: {gpu_name} compute capability "
                    f"{compute_capability[0]}.{compute_capability[1]} is below the FP16 backend requirement (7.0)."
                )
                self._preflight_blocked = True
                self.start_button.setEnabled(False)
                return
            if selected_precision == "bf16" and compute_capability < (8, 0):
                self.preflight_summary.setText(
                    f"Preflight blocked: {gpu_name} compute capability "
                    f"{compute_capability[0]}.{compute_capability[1]} does not support the selected BF16 path."
                )
                self._preflight_blocked = True
                self.start_button.setEnabled(False)
                return
        static_required = float(estimate["full_training_static_gib"]) * 1.35
        if free_gib is not None and static_required > free_gib:
            self.preflight_summary.setText(
                f"Preflight blocked: {gpu_name} has {free_gib:.2f} GiB free, while static model "
                f"training state needs approximately {static_required:.2f} GiB including reserve. "
                "Activations and workspaces require additional memory."
            )
            self._preflight_blocked = True
            self.start_button.setEnabled(False)
            return
        warning = (
            "Live VRAM unavailable; runtime preflight will verify fit."
            if free_gib is None and not is_cpu else
            "Static estimate fits; runtime preflight must still verify activations and workspaces."
            if not is_cpu else "CPU FP32 selected."
        )
        free_text = f" | {gpu_name}: {free_gib:.2f} GiB free" if free_gib is not None else ""
        self.preflight_summary.setText(
            f"Ready for runtime check | {estimate['parameters']:,} parameters | "
            f"{estimate['full_training_static_gib']:.3f} GiB static training estimate | "
            f"{device_text}{free_text} | {selected_precision.upper()}. {warning}"
        )
        self._preflight_blocked = False
        self.start_button.setEnabled(self._job_id is None)

    def _sync_workspace_artifacts(self) -> None:
        """Fill untouched input fields when upstream studios publish new artifacts."""
        if not self._workspace:
            return
        fields = (
            ("config_path", "config_path", ""),
            ("token_path", "train_token_stream_path", ""),
            ("validation_path", "validation_token_stream_path", ""),
        )
        for field_name, state_name, placeholder in fields:
            field = getattr(self, field_name)
            current = field.text()
            previous_auto = self._workspace_autofill.get(field_name, placeholder)
            if current not in {placeholder, previous_auto}:
                continue
            if self._workspace.has(state_name):
                value = getattr(self._workspace, state_name)
                if current != value:
                    field.setText(value)
                self._workspace_autofill[field_name] = value
            else:
                # Clear only values that this workspace previously supplied.
                # A manually selected path is deliberately left untouched.
                if current == previous_auto:
                    field.clear()
                self._workspace_autofill[field_name] = placeholder

    @staticmethod
    def _browse_row(field, kind: str) -> QWidget:
        from PySide6.QtWidgets import QWidget, QHBoxLayout, QPushButton
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        button = QPushButton("Browse")
        button.clicked.connect(lambda: TrainingPage._browse(field, kind))
        layout.addWidget(field, 1)
        layout.addWidget(button)
        return row

    @staticmethod
    def _browse(field, kind: str) -> None:
        if kind == "config":
            path, _ = QFileDialog.getOpenFileName(None, "Choose model config", "", "JSON (*.json)")
        elif kind in {"tokens", "validation"}:
            path, _ = QFileDialog.getOpenFileName(None, "Choose packed token stream", "", "Token stream (*.bin)")
        elif kind == "checkpoint":
            path, _ = QFileDialog.getOpenFileName(None, "Choose training checkpoint", "", "PyTorch checkpoint (*.pt)")
        else:
            path = QFileDialog.getExistingDirectory(None, "Choose run output folder", field.text())
        if path:
            field.setText(path)

    def apply_recommendation(self, recommendation: dict) -> None:
        """Apply an exact measured advisor result without starting a job."""
        if recommendation.get("config_path"):
            self.config_path.setText(str(recommendation["config_path"]))
        self.batch.setValue(int(recommendation["batch_size"]))
        cuda_index = self.device.findText("CUDA")
        if cuda_index >= 0:
            self.device.setCurrentIndex(cuda_index)
        self.sequence.setValue(int(recommendation["sequence_length"]))
        precision = str(recommendation["precision"]).lower()
        precision_label = {"fp32": "FP32 (safe)", "fp16": "FP16 (CUDA)", "bf16": "BF16 (CUDA)"}.get(precision)
        if precision_label:
            index = self.precision.findText(precision_label)
            if index >= 0:
                self.precision.setCurrentIndex(index)
        self.activation_checkpointing.setChecked(
            bool(recommendation["activation_checkpointing"])
        )
        self.report.appendPlainText(
            "Applied measured Training Advisor settings. Review the inputs and "
            "token streams, then start training when ready."
        )

    def start_training(self) -> None:
        config_path = self.config_path.text()
        token_path = self.token_path.text()
        output_path = self.output_path.text()
        if self._preflight_blocked:
            QMessageBox.warning(self, "Training preflight blocked", self.preflight_summary.text())
            return
        if not config_path.strip() or not token_path.strip():
            QMessageBox.information(
                self, "Training inputs required",
                "Choose a saved architecture config and a prepared .bin token stream first.",
            )
            return
        args = (
            config_path, token_path, output_path, self.steps.value(), self.batch.value(),
            self.sequence.value(), self.accumulation.value(), self.learning_rate.value(),
            self.device.currentText(), self.validation_path.text(), self.resume_path.text(),
            self.precision.currentText().split(" ", 1)[0], self.activation_checkpointing.isChecked(),
            self.preflight.isChecked(),
        )
        self.report.setPlainText("Preparing scratch-training job...")
        self._job_id = self._jobs.submit(
            f"Scratch training: {Path(output_path).name}",
            lambda cancel, report: _execute_training(*args, cancel, report),
        )
        self.start_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.cancel_button.setText("Cancel run")
        self.progress.setValue(0)

    def cancel_training(self) -> None:
        if self._job_id and self._jobs.cancel(self._job_id):
            self.cancel_button.setEnabled(False)
            self.cancel_button.setText("Cancelling…")
            self.report.appendPlainText("Cancellation requested. Finishing the current training step…")

    def _on_progress(self, job_id: str, percent: int, message: str) -> None:
        if job_id != self._job_id:
            return
        self.progress.setValue(max(0, min(100, percent)))
        if message.startswith("PREFLIGHT_CONFIG "):
            import json
            try:
                self.apply_recommendation(json.loads(message[len("PREFLIGHT_CONFIG "):]))
                self.report.appendPlainText("Applied the safer preflight configuration to Training Studio.")
                return
            except (TypeError, ValueError, KeyError):
                pass
        if message.startswith("METRICS "):
            import json
            try:
                metrics = json.loads(message[8:])
                line = (
                    f"Step {metrics['step']:,}/{metrics['total_steps']:,} | "
                    f"loss {metrics['train_loss']:.4f} | "
                    f"{metrics.get('tokens_per_second', 0):.1f} tokens/s"
                )
                if "validation_loss" in metrics:
                    line += f" | validation {metrics['validation_loss']:.4f}"
                self.report.appendPlainText(line)
                return
            except (KeyError, TypeError, ValueError):
                pass
        self.report.appendPlainText(message)

    def _finish_ui(self) -> None:
        self._job_id = None
        self.start_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.cancel_button.setText("Cancel run")
        self._refresh_preflight()

    def _on_success(self, job_id: str, result: object) -> None:
        if job_id != self._job_id or not isinstance(result, dict):
            return
        self.report.appendPlainText(
            f"\nTraining {result['status']} on {result.get('device', 'unknown device')}."
            f"\nDevice: {result.get('device_name', result.get('device', 'unknown'))}"
            f"\nFinal step: {result['step']:,}"
            f"\nLatest loss: {result['train_loss']:.4f}"
            f"\nCheckpoint: {result['checkpoint']}"
            f"\nMetrics: {result['metrics']}"
        )
        if result.get("preflight"):
            check = result["preflight"]
            self.report.appendPlainText(
                f"\nPreflight: {check.get('evidence')} | peak {check.get('peak_allocated_mib', 'n/a')} MiB"
            )
        if self._workspace:
            self._workspace.set_last_run(self.output_path.text())
        self._finish_ui()

    def _on_failure(self, job_id: str, details: str) -> None:
        if job_id == self._job_id:
            message = details.strip().splitlines()[-1] if details.strip() else "Unknown error"
            self.report.appendPlainText(f"\nTraining failed: {message}")
            self.failure_details.setPlainText(details)
            self.details_toggle.setChecked(False)
            self.details_toggle.show()
            self.report.appendPlainText("Expand diagnostic details below for the full traceback.")
            self._finish_ui()

    def _on_cancelled(self, job_id: str) -> None:
        if job_id == self._job_id:
            self.report.appendPlainText("\nTraining cancelled. The latest completed step was checkpointed.")
            self._finish_ui()

