"""Live view of measured scratch-training metrics and optimisation events."""
from __future__ import annotations

import json

from PySide6.QtWidgets import (
    QGroupBox, QHBoxLayout, QLabel, QPlainTextEdit, QProgressBar,
    QVBoxLayout, QWidget, QCheckBox, QGridLayout,
)

from model_forge.app.loss_chart import LossChart
from model_forge.core.jobs import JobManager


class LiveTimelinePage(QWidget):
    MAX_PLOT_POINTS = 2000

    def __init__(self, jobs: JobManager) -> None:
        super().__init__()
        self._active_job_id: str | None = None
        self._training_losses: list[float] = []
        self._training_steps: list[int] = []
        self._validation_losses: list[float] = []
        self._validation_steps: list[int] = []
        self._step_durations: list[float] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(10)
        heading = QLabel("Live Optimisation Timeline")
        heading.setStyleSheet("font-size: 22px; font-weight: 600;")
        intro = QLabel(
            "Live measurements from the training engine: loss, throughput, gradient "
            "norm, CUDA memory, GPU utilisation and temperature. Validation points are plotted at their actual steps."
        )
        intro.setWordWrap(True)

        self.state = QLabel("Waiting for a scratch-training run")
        self.step = QLabel("Step: 0 / 0")
        self.loss = QLabel("Training loss: --")
        self.validation = QLabel("Validation loss: --")
        self.throughput = QLabel("Throughput: --")
        self.elapsed = QLabel("Elapsed: --")
        self.eta = QLabel("ETA: --")
        self.gradient = QLabel("Gradient norm: --")
        self.gpu_memory = QLabel("GPU memory: --")
        self.peak_memory = QLabel("Peak GPU memory: --")
        self.gpu_activity = QLabel("GPU activity: --")
        labels = (
            self.state, self.step, self.loss, self.validation, self.throughput,
            self.elapsed, self.eta, self.gradient, self.gpu_memory, self.peak_memory,
            self.gpu_activity,
        )
        for label in labels:
            label.setStyleSheet("font-weight: 600;")
        metrics_grid = QGridLayout()
        for index, label in enumerate(labels[1:]):
            metrics_grid.addWidget(label, index // 3, index % 3)
        layout.addLayout(metrics_grid)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.chart = LossChart()
        self.follow_latest = QCheckBox("Auto-follow latest")
        self.follow_latest.setChecked(True)
        self.follow_latest.toggled.connect(lambda enabled: self._refresh_chart() if enabled else None)
        self.log_scale = QCheckBox("Logarithmic Y axis")
        self.log_scale.toggled.connect(self.chart.set_log_scale)
        chart_group = QGroupBox("Training and validation loss")
        chart_layout = QVBoxLayout(chart_group)
        chart_controls = QHBoxLayout()
        chart_controls.addWidget(self.follow_latest)
        chart_controls.addWidget(self.log_scale)
        chart_controls.addStretch(1)
        chart_layout.addLayout(chart_controls)
        chart_layout.addWidget(self.chart)

        self.events = QPlainTextEdit()
        self.events.setReadOnly(True)
        self.events.setMaximumBlockCount(500)
        self.events.setPlaceholderText("Training events will appear here as the run progresses.")
        self.auto_scroll_events = QCheckBox("Auto-scroll event stream")
        self.auto_scroll_events.setChecked(True)
        events_group = QGroupBox("Optimisation event stream")
        events_layout = QVBoxLayout(events_group)
        events_layout.addWidget(self.auto_scroll_events)
        events_layout.addWidget(self.events)

        layout.addWidget(heading)
        layout.addWidget(intro)
        layout.addWidget(self.state)
        layout.addWidget(self.progress)
        layout.addWidget(chart_group, 2)
        layout.addWidget(events_group, 1)

        jobs.job_started.connect(self._on_started)
        jobs.job_progress.connect(self._on_progress)
        jobs.job_succeeded.connect(self._on_success)
        jobs.job_failed.connect(self._on_failure)
        jobs.job_cancelled.connect(self._on_cancelled)

    def _append_event(self, message: str) -> None:
        scroll_bar = self.events.verticalScrollBar()
        previous_value = scroll_bar.value()
        self.events.appendPlainText(message)
        if self.auto_scroll_events.isChecked():
            scroll_bar.setValue(scroll_bar.maximum())
        else:
            scroll_bar.setValue(min(previous_value, scroll_bar.maximum()))

    @staticmethod
    def _format_duration(seconds: float) -> str:
        seconds = max(0, int(seconds))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"

    @classmethod
    def _append_bounded(cls, values: list, value: object) -> None:
        values.append(value)
        if len(values) > cls.MAX_PLOT_POINTS:
            del values[: len(values) - cls.MAX_PLOT_POINTS]

    def _refresh_chart(self) -> None:
        if not self.follow_latest.isChecked():
            return
        self.chart.set_series(
            self._training_losses, self._validation_losses,
            self._training_steps, self._validation_steps,
        )

    def _on_started(self, job_id: str, name: str) -> None:
        if not name.startswith("Scratch training:"):
            return
        self._active_job_id = job_id
        self._training_losses = []
        self._training_steps = []
        self._validation_losses = []
        self._validation_steps = []
        self._step_durations = []
        self.progress.setValue(0)
        self.step.setText("Step: 0 / 0")
        self.loss.setText("Training loss: --")
        self.validation.setText("Validation loss: --")
        self.throughput.setText("Throughput: --")
        self.elapsed.setText("Elapsed: 00:00")
        self.eta.setText("ETA: --")
        self.gradient.setText("Gradient norm: --")
        self.gpu_memory.setText("GPU memory: --")
        self.peak_memory.setText("Peak GPU memory: --")
        self.gpu_activity.setText("GPU activity: --")
        self._refresh_chart()
        self.state.setText(f"Running: {name}")
        self.events.appendPlainText(f"RUN STARTED | {name}")

    def _on_progress(self, job_id: str, percent: int, message: str) -> None:
        if job_id != self._active_job_id:
            return
        self.progress.setValue(percent)
        if not message.startswith("METRICS "):
            if message:
                self.events.appendPlainText(message)
            return
        try:
            metrics = json.loads(message[8:])
            step, total = int(metrics["step"]), int(metrics["total_steps"])
            loss = float(metrics["train_loss"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            self.events.appendPlainText("Ignored malformed structured training metrics.")
            return

        self.step.setText(f"Step: {step:,} / {total:,}")
        self.loss.setText(f"Training loss: {loss:.4f}")
        self._append_bounded(self._training_steps, step)
        self._append_bounded(self._training_losses, loss)
        if "validation_loss" in metrics:
            value = float(metrics["validation_loss"])
            self.validation.setText(f"Validation loss: {value:.4f}")
            self._append_bounded(self._validation_steps, step)
            self._append_bounded(self._validation_losses, value)

        duration = float(metrics.get("step_seconds", 0.0))
        if duration > 0:
            self._append_bounded(self._step_durations, duration)
        elapsed = float(metrics.get("elapsed_seconds", sum(self._step_durations)))
        remaining = float(metrics.get("eta_seconds", 0.0))
        self.elapsed.setText(f"Elapsed: {self._format_duration(elapsed)}")
        self.eta.setText(
            f"ETA: {self._format_duration(remaining)}"
            if step < total and (remaining > 0 or elapsed > 0) else "ETA: 00:00"
        )

        if "tokens_per_second" in metrics:
            self.throughput.setText(f"Throughput: {float(metrics['tokens_per_second']):,.1f} tok/s")
        if "gradient_norm" in metrics:
            self.gradient.setText(f"Gradient norm: {float(metrics['gradient_norm']):.4f}")
        if "gpu_memory_allocated_bytes" in metrics:
            allocated = metrics["gpu_memory_allocated_bytes"] / (1024 ** 3)
            self.gpu_memory.setText(f"GPU memory: {allocated:.2f} GiB allocated")
            peak = metrics.get("gpu_peak_memory_allocated_bytes", 0) / (1024 ** 3)
            self.peak_memory.setText(f"Peak GPU memory: {peak:.2f} GiB")
        devices = metrics.get("gpu_devices", [])
        if devices:
            summaries = []
            for device in devices:
                short_id = str(device.get("uuid", "GPU"))[-8:]
                util = device.get("utilization_percent")
                temp = device.get("temperature_c")
                memory_used = device.get("memory_used_mib")
                memory_total = device.get("memory_total_mib")
                parts = [short_id]
                if util is not None:
                    parts.append(f"{util:.0f}%")
                if temp is not None:
                    parts.append(f"{temp:.0f} C")
                if memory_used is not None and memory_total is not None:
                    parts.append(f"{memory_used:.0f}/{memory_total:.0f} MiB")
                summaries.append(" | ".join(parts))
            self.gpu_activity.setText("GPU activity:    " + "       /       ".join(summaries))
        self._refresh_chart()
        event = (
            f"STEP {step:,}/{total:,} | LOSS {loss:.5f} | "
            f"{float(metrics.get('tokens_per_second', 0)):.1f} TOK/S"
        )
        if "validation_loss" in metrics:
            event += f" | VAL {float(metrics['validation_loss']):.5f}"
        self.events.appendPlainText(event)

    def _on_success(self, job_id: str, result: object) -> None:
        if job_id != self._active_job_id or not isinstance(result, dict):
            return
        history = result.get("history", [])
        if history:
            training_rows = [row for row in history if "train_loss" in row][-self.MAX_PLOT_POINTS:]
            self._training_steps = [int(row["step"]) for row in training_rows]
            self._training_losses = [float(row["train_loss"]) for row in training_rows]
            validation_rows = [row for row in history if "validation_loss" in row][-self.MAX_PLOT_POINTS:]
            self._validation_steps = [int(row["step"]) for row in validation_rows]
            self._validation_losses = [float(row["validation_loss"]) for row in validation_rows]
            self._refresh_chart()
        self.progress.setValue(100 if result.get("status") == "completed" else self.progress.value())
        self.state.setText(f"Run {result.get('status', 'finished')}")
        self.events.appendPlainText(
            f"RUN {str(result.get('status', 'finished')).upper()} | "
            f"step {result.get('step', 0)} | device {result.get('device', 'unknown')}"
        )
        self._active_job_id = None

    def _on_failure(self, job_id: str, details: str) -> None:
        if job_id != self._active_job_id:
            return
        self.state.setText("Training failed")
        self.events.appendPlainText("RUN FAILED")
        self.events.appendPlainText(details[-4000:])
        self._active_job_id = None

    def _on_cancelled(self, job_id: str) -> None:
        if job_id != self._active_job_id:
            return
        self.state.setText("Training cancelled")
        self.events.appendPlainText("RUN CANCELLED")
        self._active_job_id = None
