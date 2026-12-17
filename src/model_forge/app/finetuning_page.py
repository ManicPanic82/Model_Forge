"""Pretrained-model supervised fine-tuning studio."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from model_forge.app.workspace_state import WorkspaceState
from model_forge.core.jobs import JobManager
from model_forge.core.settings import SettingsStore
from model_forge.finetuning.backend import run_sft
from model_forge.finetuning.capabilities import (
    FineTuningCapabilities,
    probe_finetuning_capabilities,
)
from model_forge.finetuning.config import FineTuningConfig


class FineTuningPage(QWidget):
    """UI for text-only SFT with LoRA/QLoRA and explicit user-started jobs."""

    def __init__(
        self,
        jobs: JobManager,
        workspace: WorkspaceState | None = None,
        parent: QWidget | None = None,
        *,
        auto_probe: bool = True,
    ) -> None:
        super().__init__(parent)
        self._jobs = jobs
        self._workspace = workspace
        self._settings = QSettings("ManicPanic82", "Model Forge")
        self._capabilities: FineTuningCapabilities | None = None
        self._precision_user_selected = False
        self._capability_job_id: str | None = None
        self._training_job_id: str | None = None
        self._manual_train = False
        self._manual_validation = False
        self._dataset_manifest_path = ""

        self._build_ui()
        self._restore_preferences()
        self._jobs.job_progress.connect(self._on_job_progress)
        self._jobs.job_succeeded.connect(self._on_job_succeeded)
        self._jobs.job_failed.connect(self._on_job_failed)
        self._jobs.job_cancelled.connect(self._on_job_cancelled)
        if self._workspace is not None:
            self._workspace.changed.connect(self._sync_workspace_artifacts)
            self._sync_workspace_artifacts()
        if auto_probe:
            self.refresh_capabilities()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(10)

        heading = QLabel("Fine-Tuning Studio")
        heading.setStyleSheet("font-size: 22px; font-weight: 600;")
        root.addWidget(heading)
        intro = QLabel(
            "Adapt a pretrained decoder model with LoRA or QLoRA. The base model is kept "
            "separate and unchanged. This first SFT path accepts text-only conversations; "
            "tool-call and multimodal training are handled in later milestones."
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        self.base_model_input = QLineEdit()
        self.base_model_input.setPlaceholderText(
            "Hub model ID or local Hugging Face model directory"
        )
        model_row = QHBoxLayout()
        model_row.addWidget(self.base_model_input, 1)
        browse_model = QPushButton("Browse model")
        browse_model.clicked.connect(self._browse_model)
        model_row.addWidget(browse_model)
        model_widget = QWidget()
        model_widget.setLayout(model_row)
        form.addRow("Base model", model_widget)

        self.revision_input = QLineEdit()
        self.revision_input.setPlaceholderText(
            "Required for Hub models: immutable 40-character commit SHA"
        )
        form.addRow("Hub revision", self.revision_input)

        self.train_dataset_input = QLineEdit()
        self.train_dataset_input.setReadOnly(True)
        train_row = QHBoxLayout()
        train_row.addWidget(self.train_dataset_input, 1)
        browse_train = QPushButton("Browse")
        browse_train.clicked.connect(self._browse_train_dataset)
        train_row.addWidget(browse_train)
        train_widget = QWidget()
        train_widget.setLayout(train_row)
        form.addRow("Training split", train_widget)

        self.validation_dataset_input = QLineEdit()
        self.validation_dataset_input.setReadOnly(True)
        validation_row = QHBoxLayout()
        validation_row.addWidget(self.validation_dataset_input, 1)
        browse_validation = QPushButton("Browse")
        browse_validation.clicked.connect(self._browse_validation_dataset)
        validation_row.addWidget(browse_validation)
        validation_widget = QWidget()
        validation_widget.setLayout(validation_row)
        form.addRow("Validation split", validation_widget)

        self.output_dir_input = QLineEdit()
        output_row = QHBoxLayout()
        output_row.addWidget(self.output_dir_input, 1)
        browse_output = QPushButton("Browse")
        browse_output.clicked.connect(self._browse_output_dir)
        output_row.addWidget(browse_output)
        output_widget = QWidget()
        output_widget.setLayout(output_row)
        form.addRow("Run output directory", output_widget)

        self.backend_combo = QComboBox()
        self.backend_combo.addItem("TRL + PEFT", "trl")
        self.backend_combo.currentIndexChanged.connect(self._update_method_precision)
        form.addRow("Backend", self.backend_combo)

        self.method_combo = QComboBox()
        self.method_combo.addItem("LoRA", "lora")
        self.method_combo.currentIndexChanged.connect(self._update_method_precision)
        form.addRow("Fine-tuning method", self.method_combo)

        self.device_combo = QComboBox()
        self.device_combo.addItem("Checking CUDA devices...", 0)
        self.device_combo.currentIndexChanged.connect(self._update_method_precision)
        form.addRow("GPU (VRAM is not pooled)", self.device_combo)

        self.precision_combo = QComboBox()
        self.precision_combo.addItem("FP32", "fp32")
        self.precision_combo.currentIndexChanged.connect(self._mark_precision_selected)
        form.addRow("Compute precision", self.precision_combo)

        self.sequence_spin = QSpinBox()
        self.sequence_spin.setRange(128, 131072)
        self.sequence_spin.setSingleStep(128)
        self.sequence_spin.setValue(512)
        form.addRow("Maximum sequence length", self.sequence_spin)

        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 16)
        self.batch_spin.setValue(1)
        form.addRow("Per-device batch size", self.batch_spin)

        self.accumulation_spin = QSpinBox()
        self.accumulation_spin.setRange(1, 256)
        self.accumulation_spin.setValue(8)
        form.addRow("Gradient accumulation", self.accumulation_spin)

        self.learning_rate_spin = QDoubleSpinBox()
        self.learning_rate_spin.setDecimals(6)
        self.learning_rate_spin.setRange(0.000001, 0.1)
        self.learning_rate_spin.setSingleStep(0.00001)
        self.learning_rate_spin.setValue(0.0001)
        form.addRow("Learning rate", self.learning_rate_spin)

        self.epochs_spin = QDoubleSpinBox()
        self.epochs_spin.setDecimals(1)
        self.epochs_spin.setRange(0.1, 100.0)
        self.epochs_spin.setValue(1.0)
        form.addRow("Epochs", self.epochs_spin)

        self.max_steps_spin = QSpinBox()
        self.max_steps_spin.setRange(1, 1000000)
        self.max_steps_spin.setValue(100)
        form.addRow("Maximum training steps", self.max_steps_spin)

        self.lora_rank_spin = QSpinBox()
        self.lora_rank_spin.setRange(1, 256)
        self.lora_rank_spin.setValue(8)
        form.addRow("LoRA rank", self.lora_rank_spin)

        self.gradient_checkpointing_check = QCheckBox("Enable gradient checkpointing")
        self.gradient_checkpointing_check.setChecked(True)
        form.addRow("", self.gradient_checkpointing_check)
        self.assistant_loss_check = QCheckBox("Calculate loss on assistant tokens only")
        form.addRow("", self.assistant_loss_check)
        self.packing_check = QCheckBox("Pack short examples into sequences")
        form.addRow("", self.packing_check)

        root.addLayout(form)

        split_row = QHBoxLayout()
        use_workspace = QPushButton("Use workspace splits")
        use_workspace.clicked.connect(self.use_workspace_splits)
        split_row.addWidget(use_workspace)
        self.refresh_button = QPushButton("Check backend compatibility")
        self.refresh_button.clicked.connect(self.refresh_capabilities)
        split_row.addWidget(self.refresh_button)
        split_row.addStretch(1)
        root.addLayout(split_row)

        self.status_label = QLabel("Fine-tuning capabilities have not been checked.")
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        root.addWidget(self.progress_bar)

        action_row = QHBoxLayout()
        self.start_button = QPushButton("Start fine-tuning")
        self.start_button.setMinimumHeight(36)
        self.start_button.setEnabled(False)
        self.start_button.clicked.connect(self.start_finetuning)
        action_row.addWidget(self.start_button)
        self.cancel_button = QPushButton("Cancel fine-tuning")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_finetuning)
        action_row.addWidget(self.cancel_button)
        action_row.addStretch(1)
        root.addLayout(action_row)

        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setMaximumHeight(150)
        self.report.setPlaceholderText("Backend checks, training metrics and saved artifacts appear here.")
        root.addWidget(self.report)
        root.addStretch(1)

    def _restore_preferences(self) -> None:
        self._settings.beginGroup("fine_tuning")
        self.base_model_input.setText(self._settings.value("base_model", "", type=str))
        self.revision_input.setText(self._settings.value("revision", "", type=str))
        self._settings.endGroup()
        self.output_dir_input.setText(str(self._new_output_dir()))

    def _new_output_dir(self) -> Path:
        root = SettingsStore().load_paths().outputs / "fine_tuning"
        run_name = datetime.now(UTC).strftime("sft-%Y%m%dT%H%M%S%fZ")
        return root / run_name

    def _sync_workspace_artifacts(self) -> None:
        if self._workspace is None:
            return
        if not self._manual_train:
            path = self._workspace.train_split_path if self._workspace.has("train_split_path") else ""
            self.train_dataset_input.setText(path)
        if not self._manual_validation:
            path = (
                self._workspace.validation_split_path
                if self._workspace.has("validation_split_path") else ""
            )
            self.validation_dataset_input.setText(path)
        if not self._manual_train and not self._manual_validation:
            self._dataset_manifest_path = (
                self._workspace.dataset_path if self._workspace.has("dataset_path") else ""
            )

    def use_workspace_splits(self) -> None:
        self._manual_train = False
        self._manual_validation = False
        self._sync_workspace_artifacts()

    def _browse_model(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Select local Hugging Face model")
        if selected:
            self.base_model_input.setText(selected)
            self.revision_input.clear()

    def _browse_train_dataset(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self, "Select training JSONL split", "", "JSON Lines (*.jsonl *.ndjson)"
        )
        if not selected:
            return
        if self._workspace and self._workspace.has("test_split_path"):
            if Path(selected).resolve() == Path(self._workspace.test_split_path).resolve():
                QMessageBox.warning(self, "Reserved test split", "The test split is reserved for final evaluation.")
                return
        self.train_dataset_input.setText(str(Path(selected).resolve()))
        self._manual_train = not (
            self._workspace and self._workspace.has("train_split_path")
            and Path(selected).resolve() == Path(self._workspace.train_split_path).resolve()
        )
        if self._manual_train:
            self._dataset_manifest_path = ""
            if not self._manual_validation:
                self.validation_dataset_input.clear()
                self._manual_validation = True

    def _browse_validation_dataset(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self, "Select validation JSONL split", "", "JSON Lines (*.jsonl *.ndjson)"
        )
        if not selected:
            return
        if self._workspace and self._workspace.has("test_split_path"):
            if Path(selected).resolve() == Path(self._workspace.test_split_path).resolve():
                QMessageBox.warning(self, "Reserved test split", "The test split is reserved for final evaluation.")
                return
        self.validation_dataset_input.setText(str(Path(selected).resolve()))
        self._manual_validation = not (
            self._workspace and self._workspace.has("validation_split_path")
            and Path(selected).resolve() == Path(self._workspace.validation_split_path).resolve()
        )
        if self._manual_validation:
            self._dataset_manifest_path = ""

    def _browse_output_dir(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Select fine-tuning output directory")
        if selected:
            self.output_dir_input.setText(selected)

    def _mark_precision_selected(self, *_args: object) -> None:
        self._precision_user_selected = True

    def _update_method_precision(self, *_args: object) -> None:
        if self._capabilities is None:
            return
        device_index = self.device_combo.currentData()
        backend = self.backend_combo.currentData()
        device = next(
            (item for item in self._capabilities.devices if item.index == device_index),
            None,
        )
        if backend == "unsloth" and device_index not in self._capabilities.unsloth_device_indices:
            self.backend_combo.blockSignals(True)
            self.backend_combo.setCurrentIndex(max(0, self.backend_combo.findData("trl")))
            self.backend_combo.blockSignals(False)
            backend = "trl"

        current_method = self.method_combo.currentData()
        self.method_combo.blockSignals(True)
        self.method_combo.clear()
        self.method_combo.addItem("LoRA", "lora")
        if device_index in self._capabilities.qlora_device_indices:
            if backend != "unsloth" or device_index in self._capabilities.unsloth_device_indices:
                self.method_combo.addItem("QLoRA (4-bit NF4)", "qlora")
        method_index = self.method_combo.findData(current_method)
        self.method_combo.setCurrentIndex(max(0, method_index))
        self.method_combo.blockSignals(False)

        qlora_selected = self.method_combo.currentData() == "qlora"
        current_precision = self.precision_combo.currentData()
        self.precision_combo.blockSignals(True)
        self.precision_combo.clear()
        fp16_minimum = (6, 0) if qlora_selected else (7, 0)
        fp16_supported = (
            device is not None
            and device.compute_capability
            and device.compute_capability >= fp16_minimum
        )
        if not qlora_selected:
            self.precision_combo.addItem("FP32", "fp32")
        if fp16_supported:
            self.precision_combo.addItem("FP16", "fp16")

        preferred_precision = current_precision if self._precision_user_selected else (
            "fp16" if fp16_supported else "fp32"
        )
        precision_index = self.precision_combo.findData(preferred_precision)
        if precision_index < 0:
            self._precision_user_selected = False
            preferred_precision = "fp16" if fp16_supported else "fp32"
            precision_index = self.precision_combo.findData(preferred_precision)
        self.precision_combo.setCurrentIndex(max(0, precision_index))
        self.precision_combo.blockSignals(False)

    def _populate_capabilities(self) -> None:
        capabilities = self._capabilities
        if capabilities is None:
            return
        previous_device = self.device_combo.currentData()
        self.device_combo.clear()
        for device in capabilities.devices:
            capability = (
                f"CC {device.compute_capability[0]}.{device.compute_capability[1]}"
                if device.compute_capability else "CC unknown"
            )
            vram = f"{device.total_vram_mib:,} MiB" if device.total_vram_mib else "VRAM unknown"
            self.device_combo.addItem(
                f"{device.index}: {device.name} · {vram} · {capability}",
                device.index,
            )
        if not capabilities.devices:
            self.device_combo.addItem("No CUDA GPU detected", -1)
        previous_index = self.device_combo.findData(previous_device)
        if previous_index >= 0:
            self.device_combo.setCurrentIndex(previous_index)

        previous_backend = self.backend_combo.currentData()
        self.backend_combo.clear()
        self.backend_combo.addItem("TRL + PEFT", "trl")
        if capabilities.unsloth_device_indices:
            self.backend_combo.addItem("Unsloth + TRL", "unsloth")
        backend_index = self.backend_combo.findData(previous_backend)
        self.backend_combo.setCurrentIndex(max(0, backend_index))
        self._update_method_precision()

        if capabilities.core_sft_ready:
            self.status_label.setText(
                "Core SFT packages detected. Device eligibility is shown in the selectors; "
                "package detection is not a completed GPU training smoke test."
            )
        else:
            self.status_label.setText(
                "Fine-tuning dependencies or CUDA are incomplete. Install the optional "
                "finetuning extra in a compatible environment, then refresh this check."
            )
        if capabilities.notes:
            self.report.setPlainText("\n".join(capabilities.notes))
        self.start_button.setEnabled(
            capabilities.core_sft_ready and bool(capabilities.devices)
        )

    def refresh_capabilities(self) -> None:
        if self._training_job_id or self._capability_job_id:
            return
        self.status_label.setText("Checking optional packages and CUDA device capabilities...")
        self.refresh_button.setEnabled(False)
        self._capability_job_id = self._jobs.submit(
            "Fine-tuning capability scan",
            lambda _cancel, _report: probe_finetuning_capabilities(),
        )

    def build_config(self) -> FineTuningConfig:
        train_text = self.train_dataset_input.text().strip()
        validation_text = self.validation_dataset_input.text().strip()
        device_index = self.device_combo.currentData()
        return FineTuningConfig(
            base_model=self.base_model_input.text().strip(),
            revision=self.revision_input.text().strip() or None,
            train_dataset=Path(train_text),
            validation_dataset=Path(validation_text) if validation_text else None,
            dataset_manifest_path=(
                Path(self._dataset_manifest_path) if self._dataset_manifest_path else None
            ),
            output_dir=Path(self.output_dir_input.text().strip()),
            backend=str(self.backend_combo.currentData() or "trl"),
            method=str(self.method_combo.currentData() or "lora"),
            device_index=int(device_index) if device_index is not None else 0,
            precision=str(self.precision_combo.currentData() or "fp32"),
            max_seq_length=self.sequence_spin.value(),
            per_device_train_batch_size=self.batch_spin.value(),
            gradient_accumulation_steps=self.accumulation_spin.value(),
            learning_rate=self.learning_rate_spin.value(),
            num_train_epochs=self.epochs_spin.value(),
            max_steps=self.max_steps_spin.value(),
            lora_rank=self.lora_rank_spin.value(),
            gradient_checkpointing=self.gradient_checkpointing_check.isChecked(),
            assistant_only_loss=self.assistant_loss_check.isChecked(),
            packing=self.packing_check.isChecked(),
        )

    def start_finetuning(self) -> None:
        if self._capabilities is None or not self._capabilities.core_sft_ready:
            QMessageBox.information(self, "Fine-tuning unavailable", "Refresh capabilities and resolve missing dependencies first.")
            return
        config = self.build_config()
        errors = config.validate()
        if errors:
            QMessageBox.warning(self, "Fine-tuning settings need attention", "\n".join(errors))
            return
        self._settings.beginGroup("fine_tuning")
        self._settings.setValue("base_model", config.base_model)
        self._settings.setValue("revision", config.revision or "")
        self._settings.endGroup()
        self.progress_bar.setValue(0)
        self.report.setPlainText("Preparing fine-tuning job...")
        self._training_job_id = self._jobs.submit(
            f"SFT: {config.base_model}",
            lambda cancel_event, report: run_sft(config, cancel_event, report),
        )
        self.start_button.setEnabled(False)
        self.refresh_button.setEnabled(False)
        self.cancel_button.setEnabled(True)

    def cancel_finetuning(self) -> None:
        if self._training_job_id:
            self._jobs.cancel(self._training_job_id)
            self.status_label.setText("Cancellation requested. The trainer will stop at a safe step boundary.")

    def _on_job_progress(self, job_id: str, percent: int, message: str) -> None:
        if job_id == self._training_job_id:
            self.progress_bar.setValue(percent)
            if message:
                self.status_label.setText(message)

    def _on_job_succeeded(self, job_id: str, result: object) -> None:
        if job_id == self._capability_job_id:
            self._capability_job_id = None
            self._capabilities = result
            self._populate_capabilities()
            self.refresh_button.setEnabled(True)
            return
        if job_id != self._training_job_id:
            return
        self._training_job_id = None
        result_data = result if isinstance(result, dict) else {}
        if self._workspace is not None:
            self._workspace.set_finetuning_run(result_data)
        self.progress_bar.setValue(100)
        self.status_label.setText("Fine-tuning completed. The base model remains unchanged.")
        self.report.setPlainText(
            "Adapter saved:\n"
            f"{result_data.get('adapter_dir', '')}\n\n"
            "Run manifest:\n"
            f"{result_data.get('manifest_path', '')}\n\n"
            f"Final step: {result_data.get('global_step', 0)}"
        )
        self.cancel_button.setEnabled(False)
        self.refresh_button.setEnabled(True)
        self.start_button.setEnabled(bool(self._capabilities and self._capabilities.core_sft_ready))
        self.output_dir_input.setText(str(self._new_output_dir()))

    def _on_job_failed(self, job_id: str, details: str) -> None:
        if job_id == self._capability_job_id:
            self._capability_job_id = None
            self.status_label.setText("Fine-tuning capability scan failed.")
            self.report.setPlainText(details)
            self.refresh_button.setEnabled(True)
            return
        if job_id != self._training_job_id:
            return
        self._training_job_id = None
        self.status_label.setText("Fine-tuning failed. Review the error details.")
        self.report.setPlainText(details)
        self.cancel_button.setEnabled(False)
        self.refresh_button.setEnabled(True)
        self.start_button.setEnabled(bool(self._capabilities and self._capabilities.core_sft_ready))
        self.output_dir_input.setText(str(self._new_output_dir()))

    def _on_job_cancelled(self, job_id: str) -> None:
        if job_id == self._capability_job_id:
            self._capability_job_id = None
            self.status_label.setText("Capability scan cancelled.")
            self.refresh_button.setEnabled(True)
            return
        if job_id == self._training_job_id:
            self._training_job_id = None
            self.status_label.setText("Fine-tuning cancelled.")
            self.report.appendPlainText("The job was cancelled. Any saved partial adapter is retained in its run folder.")
            self.cancel_button.setEnabled(False)
            self.refresh_button.setEnabled(True)
            self.start_button.setEnabled(bool(self._capabilities and self._capabilities.core_sft_ready))
            self.output_dir_input.setText(str(self._new_output_dir()))
