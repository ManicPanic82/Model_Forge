"""Evaluation Lab UI for reproducible text, JSON and tool-call checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from model_forge.core.jobs import JobManager
from model_forge.core.settings import SettingsStore
from model_forge.evaluation import load_evaluation_dataset, run_evaluation
from model_forge.tools import OllamaGenerationAdapter


class EvaluationPage(QWidget):
    """Run a held-out JSONL suite against a local Ollama model."""

    def __init__(self, jobs: JobManager) -> None:
        super().__init__()
        self._jobs = jobs
        self._job_id: str | None = None
        paths = SettingsStore().load_paths()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(12)

        heading = QLabel("Evaluation Lab")
        heading.setStyleSheet("font-size: 22px; font-weight: 600;")
        intro = QLabel(
            "Run a reproducible held-out suite against a local Ollama model. "
            "The first evaluator scores normalized text, JSON output and tool-call selection "
            "without executing evaluation tool calls."
        )
        intro.setWordWrap(True)

        form = QFormLayout()
        self.endpoint_input = QLineEdit("http://127.0.0.1:11434")
        self.model_input = QLineEdit()
        self.model_input.setPlaceholderText("Ollama model name, for example qwen3.5:4b")
        self.dataset_input = QLineEdit()
        self.dataset_input.setPlaceholderText("Choose an evaluation .jsonl file")
        dataset_browse = QPushButton("Browse")
        dataset_browse.clicked.connect(self._browse_dataset)
        dataset_row = QWidget()
        dataset_layout = QHBoxLayout(dataset_row)
        dataset_layout.setContentsMargins(0, 0, 0, 0)
        dataset_layout.addWidget(self.dataset_input, 1)
        dataset_layout.addWidget(dataset_browse)

        self.output_input = QLineEdit(str(paths.outputs / "evaluations"))
        output_browse = QPushButton("Browse")
        output_browse.clicked.connect(self._browse_output)
        output_row = QWidget()
        output_layout = QHBoxLayout(output_row)
        output_layout.setContentsMargins(0, 0, 0, 0)
        output_layout.addWidget(self.output_input, 1)
        output_layout.addWidget(output_browse)

        self.max_tokens = QSpinBox()
        self.max_tokens.setRange(16, 8192)
        self.max_tokens.setValue(256)
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(0.0, 2.0)
        self.temperature.setSingleStep(0.05)
        self.temperature.setDecimals(2)
        self.temperature.setValue(0.0)
        self.top_p = QDoubleSpinBox()
        self.top_p.setRange(0.01, 1.0)
        self.top_p.setSingleStep(0.05)
        self.top_p.setDecimals(2)
        self.top_p.setValue(1.0)
        self.timeout = QSpinBox()
        self.timeout.setRange(1, 600)
        self.timeout.setValue(180)

        form.addRow("Ollama endpoint", self.endpoint_input)
        form.addRow("Model", self.model_input)
        form.addRow("Evaluation dataset", dataset_row)
        form.addRow("Output folder", output_row)
        form.addRow("Maximum new tokens", self.max_tokens)
        form.addRow("Temperature", self.temperature)
        form.addRow("Top-p", self.top_p)
        form.addRow("Request timeout (seconds)", self.timeout)

        controls = QHBoxLayout()
        self.run_button = QPushButton("Run evaluation")
        self.run_button.setMinimumHeight(36)
        self.run_button.clicked.connect(self.start_evaluation)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_evaluation)
        controls.addWidget(self.run_button)
        controls.addWidget(self.cancel_button)
        controls.addStretch(1)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.status = QLabel(
            'Requires the optional HTTP client: python -m pip install -e ".[ollama-runtime]"'
        )
        self.status.setWordWrap(True)
        self.report = QTextEdit()
        self.report.setReadOnly(True)
        self.report.setPlaceholderText("Evaluation results and artifact paths will appear here.")

        layout.addWidget(heading)
        layout.addWidget(intro)
        layout.addLayout(form)
        layout.addLayout(controls)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        layout.addWidget(self.report, 1)

        self._jobs.job_progress.connect(self._on_progress)
        self._jobs.job_succeeded.connect(self._on_success)
        self._jobs.job_failed.connect(self._on_failure)
        self._jobs.job_cancelled.connect(self._on_cancelled)

    def _browse_dataset(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Choose evaluation dataset",
            self.dataset_input.text(),
            "JSONL files (*.jsonl *.ndjson)",
        )
        if selected:
            self.dataset_input.setText(selected)

    def _browse_output(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            "Choose evaluation output folder",
            self.output_input.text(),
        )
        if selected:
            self.output_input.setText(selected)

    def start_evaluation(self) -> None:
        dataset_path = Path(self.dataset_input.text()).expanduser()
        output_root = Path(self.output_input.text()).expanduser()
        model = self.model_input.text().strip()
        endpoint = self.endpoint_input.text().strip()
        if not model:
            QMessageBox.information(self, "Model required", "Enter an Ollama model name.")
            return
        if not dataset_path.is_file():
            QMessageBox.information(
                self, "Dataset required", "Choose an existing evaluation JSONL file."
            )
            return
        if not str(output_root).strip():
            QMessageBox.information(self, "Output folder required", "Choose an output folder.")
            return

        timeout = self.timeout.value()
        options = {
            "num_predict": self.max_tokens.value(),
            "temperature": self.temperature.value(),
            "top_p": self.top_p.value(),
        }
        config = {
            "endpoint": endpoint,
            "model": model,
            "options": options,
            "timeout_seconds": timeout,
        }

        def operation(cancel: Any, report: Any) -> dict[str, Any]:
            report(0, "Loading evaluation cases and hashing the dataset...")
            dataset = load_evaluation_dataset(dataset_path)
            with OllamaGenerationAdapter(
                endpoint,
                model,
                timeout_seconds=timeout,
                options=options,
            ) as generator:
                return run_evaluation(
                    dataset,
                    generator,
                    output_root,
                    model_label=model,
                    config=config,
                    cancel_event=cancel,
                    progress=report,
                )

        self._job_id = self._jobs.submit(f"Evaluation: {model}", operation)
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress.setValue(0)
        self.report.setPlainText("Evaluation job queued...")

    def cancel_evaluation(self) -> None:
        if self._job_id and self._jobs.cancel(self._job_id):
            self.status.setText("Cancellation requested. The current HTTP request may finish first.")

    def _on_progress(self, job_id: str, percent: int, message: str) -> None:
        if job_id != self._job_id:
            return
        self.progress.setValue(percent)
        self.status.setText(message)

    def _on_success(self, job_id: str, result: object) -> None:
        if job_id != self._job_id:
            return
        self._finish_controls()
        payload = result if isinstance(result, dict) else {}
        report = payload.get("report", {})
        metrics = report.get("results", {}).get("aggregate", {})
        lines = [
            f"Status: {report.get('status', 'unknown')}",
            f"Model: {report.get('model_label', 'unknown')}",
            f"Cases completed: {report.get('results', {}).get('completed', 0)}",
            f"Cases failed: {report.get('results', {}).get('failed', 0)}",
            "",
            "Aggregate metrics:",
        ]
        lines.extend(f"  {name}: {value:.4f}" for name, value in metrics.items())
        lines.extend([
            "",
            f"Report: {payload.get('report_path', '')}",
            f"Predictions: {payload.get('predictions_path', '')}",
        ])
        self.report.setPlainText("\n".join(lines))
        self.status.setText("Evaluation finished. The report and per-case predictions are saved.")

    def _on_failure(self, job_id: str, details: str) -> None:
        if job_id != self._job_id:
            return
        self._finish_controls()
        self.status.setText("Evaluation failed.")
        self.report.setPlainText(details)

    def _on_cancelled(self, job_id: str) -> None:
        if job_id != self._job_id:
            return
        self._finish_controls()
        self.status.setText("Evaluation cancelled. A partial report is retained if the run started.")

    def _finish_controls(self) -> None:
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self._job_id = None
