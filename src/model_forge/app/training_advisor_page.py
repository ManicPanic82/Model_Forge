"""Evidence-based Training Advisor page."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QFileDialog, QComboBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPushButton, QPlainTextEdit, QSpinBox, QVBoxLayout, QWidget,
)

from model_forge.models.config import ModelConfig
from model_forge.training.advisor import (
    architecture_fingerprint, load_benchmark_records, recommend_training,
)


class TrainingAdvisorPage(QWidget):
    """Compare a model/context against exact-device benchmark evidence."""

    recommendation_ready = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(10)

        heading = QLabel("Hardware-aware Training Advisor")
        heading.setStyleSheet("font-size: 22px; font-weight: 600;")
        intro = QLabel(
            "Load a model configuration and one or more benchmark_matrix.py JSON reports. "
            "The advisor selects the fastest exact-match measured case that leaves "
            "a memory reserve. Unknown combinations remain estimates, never guarantees."
        )
        intro.setWordWrap(True)

        self.config_path = QLineEdit()
        self.benchmark_path = QLineEdit()
        form = QFormLayout()
        form.addRow("Architecture config", self._browse_row(self.config_path, "config"))
        form.addRow("Benchmark history JSON", self._browse_row(self.benchmark_path, "benchmark"))

        self.sequence = QSpinBox()
        self.sequence.setRange(2, 1_048_576)
        self.sequence.setValue(128)
        self.precision = QComboBox()
        self.precision.addItems(["FP32", "FP16"])
        form.addRow("Requested context length", self.sequence)
        form.addRow("Precision", self.precision)

        self.run_button = QPushButton("Analyse benchmark evidence")
        self.run_button.clicked.connect(self.analyse)
        self.apply_button = QPushButton("Use recommendation in Training Studio")
        self.apply_button.setEnabled(False)
        self.apply_button.clicked.connect(self.apply_recommendation)
        self._latest_recommendation = None
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setPlaceholderText(
            "Recommendations will show their evidence class, measured speed, memory "
            "headroom and any reasons a configuration is not safe to launch."
        )

        layout.addWidget(heading)
        layout.addWidget(intro)
        layout.addLayout(form)
        layout.addWidget(self.run_button)
        layout.addWidget(self.apply_button)
        layout.addWidget(self.output, 1)

    @staticmethod
    def _browse_row(field: QLineEdit, kind: str) -> QWidget:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        button = QPushButton("Browse")
        button.clicked.connect(lambda: TrainingAdvisorPage._browse(field, kind))
        layout.addWidget(field, 1)
        layout.addWidget(button)
        return row

    @staticmethod
    def _browse(field: QLineEdit, kind: str) -> None:
        if kind == "config":
            path, _ = QFileDialog.getOpenFileName(
                None, "Choose architecture config", "", "JSON (*.json)"
            )
        else:
            paths, _ = QFileDialog.getOpenFileNames(
                None, "Choose benchmark history reports", "", "JSON (*.json)"
            )
            if paths:
                field.setText(";".join(paths))
            return
        if path:
            field.setText(path)

    def apply_recommendation(self) -> None:
        if self._latest_recommendation is not None:
            self.recommendation_ready.emit(dict(self._latest_recommendation))

    def analyse(self) -> None:
        self._latest_recommendation = None
        self.apply_button.setEnabled(False)
        try:
            if not self.config_path.text().strip() or not self.benchmark_path.text().strip():
                raise ValueError("Choose both an architecture config and benchmark JSON.")
            config = ModelConfig.load(self.config_path.text().strip())
            sequence = self.sequence.value()
            if sequence > config.max_position_embeddings:
                raise ValueError(
                    f"Requested context {sequence} exceeds this model's configured "
                    f"context limit ({config.max_position_embeddings})."
                )
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("PyTorch cannot access a CUDA device. Run a Hardware scan first.")
            device = torch.device("cuda:0")
            free_bytes, total_bytes = torch.cuda.mem_get_info(device)
            device_name = torch.cuda.get_device_name(device)
            capability = tuple(torch.cuda.get_device_capability(device))
            benchmark_paths = [item.strip() for item in self.benchmark_path.text().split(";") if item.strip()]
            _, records = load_benchmark_records(benchmark_paths)
            result = recommend_training(
                records,
                device_name=device_name,
                compute_capability=capability,
                model_parameters=config.parameter_count(),
                sequence_length=sequence,
                architecture_fingerprint=architecture_fingerprint(config),
                precision=self.precision.currentText().lower(),
                model_dtype=config.dtype,
                free_memory_mib=free_bytes / (1024 ** 2),
                total_memory_mib=total_bytes / (1024 ** 2),
            )
            self._latest_recommendation = None
            self.apply_button.setEnabled(False)
            if result.safe_to_launch and result.batch_size is not None:
                self._latest_recommendation = {
                    "config_path": self.config_path.text().strip(),
                    "batch_size": result.batch_size,
                    "sequence_length": result.sequence_length,
                    "precision": result.precision,
                    "activation_checkpointing": bool(result.activation_checkpointing),
                }
                self.apply_button.setEnabled(True)
            lines = [
                f"Evidence: {result.evidence.upper()}",
                f"Device: {result.device_name} (CC {result.compute_capability[0]}.{result.compute_capability[1]})",
                f"Model parameters: {result.model_parameters:,}",
                f"Context: {result.sequence_length:,}",
                f"Safe to launch: {'YES, subject to runtime preflight' if result.safe_to_launch else 'NO'}",
                "",
                result.rationale,
                f"Static training-state floor: {result.static_training_floor_mib:,.1f} MiB "
                "(excludes activations and workspaces).",
            ]
            if result.batch_size is not None:
                lines.extend([
                    "",
                    f"Recommended batch size: {result.batch_size}",
                    f"Activation checkpointing: {'ON' if result.activation_checkpointing else 'OFF'}",
                    f"Measured throughput: {result.tokens_per_second:,.1f} tokens/sec",
                    f"Measured peak allocated: {result.peak_allocated_mib:,.1f} MiB",
                    f"Safety reserve: {result.safety_reserve_mib:,.1f} MiB",
                ])
            if result.alternatives:
                lines.extend(["", "Measured alternatives:"])
                for item in result.alternatives:
                    lines.append(
                        f"  batch {item['batch_size']} | checkpointing "
                        f"{'ON' if item['activation_checkpointing'] else 'OFF'} | "
                        f"{item['tokens_per_second']:,.1f} tok/s | "
                        f"{item['peak_allocated_mib']:,.0f} MiB | "
                        f"{'passes memory guard' if item['fits_current_free_memory'] else 'insufficient headroom'}"
                    )
            self.output.setPlainText("\n".join(lines))
        except Exception as exc:
            QMessageBox.warning(self, "Advisor could not analyse configuration", str(exc))
