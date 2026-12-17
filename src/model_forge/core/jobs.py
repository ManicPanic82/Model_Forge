"""Small, cancellable background-job manager for long-running application work."""

from __future__ import annotations

import threading
import traceback
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot


@dataclass(frozen=True)
class JobSnapshot:
    job_id: str
    name: str
    state: str


class _JobSignals(QObject):
    started = Signal(str)
    progress = Signal(str, int, str)
    succeeded = Signal(str, object)
    failed = Signal(str, str)
    cancelled = Signal(str)


class _JobRunnable(QRunnable):
    def __init__(
        self,
        job_id: str,
        name: str,
        operation: Callable[[threading.Event, Callable[[int, str], None]], Any],
        cancel_event: threading.Event,
        signals: _JobSignals,
    ) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self.job_id = job_id
        self.name = name
        self.operation = operation
        self.cancel_event = cancel_event
        self.signals = signals

    @Slot()
    def run(self) -> None:
        self.signals.started.emit(self.job_id)
        try:
            if self.cancel_event.is_set():
                self.signals.cancelled.emit(self.job_id)
                return

            def report(percent: int, message: str = "") -> None:
                self.signals.progress.emit(
                    self.job_id, max(0, min(100, int(percent))), str(message)
                )

            result = self.operation(self.cancel_event, report)
            if self.cancel_event.is_set():
                self.signals.cancelled.emit(self.job_id)
            else:
                self.signals.succeeded.emit(self.job_id, result)
        except InterruptedError:
            self.signals.cancelled.emit(self.job_id)
        except Exception:
            self.signals.failed.emit(self.job_id, traceback.format_exc())


class JobManager(QObject):
    """Runs blocking operations off the GUI thread and exposes lifecycle signals.

    Operations receive a threading.Event and a progress callback. They should
    check the event between units of work and raise normally on failure.
    """

    job_started = Signal(str, str)
    job_progress = Signal(str, int, str)
    job_succeeded = Signal(str, object)
    job_failed = Signal(str, str)
    job_cancelled = Signal(str)
    jobs_changed = Signal()

    def __init__(self, pool: QThreadPool | None = None, parent: QObject | None = None):
        super().__init__(parent)
        self._pool = pool or QThreadPool.globalInstance()
        self._jobs: dict[str, tuple[str, str, threading.Event]] = {}
        self._signals: dict[str, _JobSignals] = {}

    def submit(
        self,
        name: str,
        operation: Callable[[threading.Event, Callable[[int, str], None]], Any],
    ) -> str:
        job_id = uuid.uuid4().hex
        cancel_event = threading.Event()
        signals = _JobSignals(self)
        signals.started.connect(self._on_started)
        signals.progress.connect(self._on_progress)
        signals.succeeded.connect(self._on_succeeded)
        signals.failed.connect(self._on_failed)
        signals.cancelled.connect(self._on_cancelled)
        self._jobs[job_id] = (name, "queued", cancel_event)
        self._signals[job_id] = signals
        self._pool.start(_JobRunnable(job_id, name, operation, cancel_event, signals))
        self.jobs_changed.emit()
        return job_id

    def cancel(self, job_id: str) -> bool:
        item = self._jobs.get(job_id)
        if item is None or item[1] not in {"queued", "running"}:
            return False
        item[2].set()
        return True

    def cancel_all(self) -> None:
        for _, _, event in self._jobs.values():
            event.set()

    def snapshots(self) -> list[JobSnapshot]:
        return [
            JobSnapshot(job_id, name, state)
            for job_id, (name, state, _) in self._jobs.items()
        ]

    @Slot(str)
    def _on_started(self, job_id: str) -> None:
        if job_id in self._jobs:
            name, _, event = self._jobs[job_id]
            self._jobs[job_id] = (name, "running", event)
            self.job_started.emit(job_id, name)
            self.jobs_changed.emit()

    @Slot(str, int, str)
    def _on_progress(self, job_id: str, percent: int, message: str) -> None:
        if job_id in self._jobs:
            self.job_progress.emit(job_id, percent, message)

    def _finish(self, job_id: str, state: str) -> None:
        item = self._jobs.get(job_id)
        if item is not None:
            self._jobs[job_id] = (item[0], state, item[2])
            completed = [
                key for key, (_, job_state, _) in self._jobs.items()
                if job_state in {"succeeded", "failed", "cancelled"}
            ]
            for old_id in completed[:-200]:
                self._jobs.pop(old_id, None)
            self.jobs_changed.emit()
        signals = self._signals.pop(job_id, None)
        if signals is not None:
            signals.deleteLater()

    @Slot(str, object)
    def _on_succeeded(self, job_id: str, result: Any) -> None:
        self._finish(job_id, "succeeded")
        self.job_succeeded.emit(job_id, result)

    @Slot(str, str)
    def _on_failed(self, job_id: str, details: str) -> None:
        self._finish(job_id, "failed")
        self.job_failed.emit(job_id, details)

    @Slot(str)
    def _on_cancelled(self, job_id: str) -> None:
        self._finish(job_id, "cancelled")
        self.job_cancelled.emit(job_id)
