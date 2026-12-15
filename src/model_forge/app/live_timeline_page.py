"""Live view of real scratch-training progress and loss history."""
from __future__ import annotations

import re

from PySide6.QtWidgets import (
    QFormLayout, QGroupBox, QHBoxLayout, QLabel, QPlainTextEdit,
    QProgressBar, QVBoxLayout, QWidget,
)

from model_forge.app.loss_chart import LossChart
from model_forge.core.jobs import JobManager


_STEP_RE = re.compile(r"Step\s+(\d+)/(\d+)\s+\|\s+loss\s+([0-9.eE+-]+)")


class LiveTimelinePage(QWidget):
    def __init__(self, jobs: JobManager) -> None:
        super().__init__()
        self._active_job_id: str | None = None
        self._training_losses: list[float] = []
        self._validation_losses: list[float] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(12)
        heading = QLabel("Live Optimisation Timeline")
        heading.setStyleSheet("font-size: 22px; font-weight: 600;")
        intro = QLabel(
            "A live record of actual training events. Loss curves are populated from "
            "the training engine, not simulated or estimated."
        )
        intro.setWordWrap(True)

        self.state = QLabel("Waiting for a scratch-training run")
        self.step = QLabel("Step: 0 / 0")
        self.loss = QLabel("Training loss: --")
        self.validation = QLabel("Validation loss: --")
        for label in (self.state, self.step, self.loss, self.validation):
            label.setStyleSheet("font-weight: 600;")
        stats = QHBoxLayout()
        for label in (self.state, self.step, self.loss, self.validation):
            stats.addWidget(label, 1)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.chart = LossChart()
        self.chart_group = QGroupBox("Training and validation loss")
        chart_layout = QVBoxLayout(self.chart_group)
        chart_layout.addWidget(self.chart)

        self.events = QPlainTextEdit()
        self.events.setReadOnly(True)
        self.events.setMaximumBlockCount(500)
        self.events.setPlaceholderText("Training events will appear here as the run progresses.")
        events_group = QGroupBox("Optimisation event stream")
        events_layout = QVBoxLayout(events_group)
        events_layout.addWidget(self.events)

        layout.addWidget(heading)
        layout.addWidget(intro)
        layout.addLayout(stats)
        layout.addWidget(self.progress)
        layout.addWidget(self.chart_group, 2)
        layout.addWidget(events_group, 1)

        jobs.job_started.connect(self._on_started)
        jobs.job_progress.connect(self._on_progress)
        jobs.job_succeeded.connect(self._on_success)
        jobs.job_failed.connect(self._on_failure)
        jobs.job_cancelled.connect(self._on_cancelled)

    def _on_started(self, job_id: str, name: str) -> None:
        if not name.startswith("Scratch training:"):
            return
        self._active_job_id = job_id
        self._training_losses = []
        self._validation_losses = []
        self.progress.setValue(0)
        self.step.setText("Step: 0 / 0")
        self.loss.setText("Training loss: --")
        self.validation.setText("Validation loss: --")
        self.chart.set_series([], [])
        self.state.setText(f"Running: {name}")
        self.events.appendPlainText(f"RUN STARTED | {name}")

    def _on_progress(self, job_id: str, percent: int, message: str) -> None:
        if job_id != self._active_job_id:
            return
        match = _STEP_RE.search(message)
        if match:
            step, total, loss = int(match.group(1)), int(match.group(2)), float(match.group(3))
            self.step.setText(f"Step: {step:,} / {total:,}")
            self.loss.setText(f"Training loss: {loss:.4f}")
            self._training_losses.append(loss)
            self.progress.setValue(percent)
            self.events.appendPlainText(f"STEP {step:,}/{total:,} | TRAIN LOSS {loss:.5f}")
            validation_match = re.search(r"validation loss\s+([0-9.eE+-]+)", message, re.IGNORECASE)
            if validation_match:
                value = float(validation_match.group(1))
                self._validation_losses.append(value)
                self.validation.setText(f"Validation loss: {value:.4f}")
                self.events.appendPlainText(f"VALIDATION | LOSS {value:.5f}")
            self.chart.set_series(self._training_losses, self._validation_losses)
        elif message:
            self.events.appendPlainText(message)

    def _on_success(self, job_id: str, result: object) -> None:
        if job_id != self._active_job_id or not isinstance(result, dict):
            return
        history = result.get("history", [])
        train = [row["train_loss"] for row in history if "train_loss" in row]
        validation = [row["validation_loss"] for row in history if "validation_loss" in row]
        if train:
            self._training_losses = [float(value) for value in train]
            self._validation_losses = [float(value) for value in validation]
            self.chart.set_series(self._training_losses, self._validation_losses)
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
