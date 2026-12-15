"""Simple job monitor for background work."""

from __future__ import annotations

from PySide6.QtWidgets import QLabel, QListWidget, QPushButton, QVBoxLayout, QWidget

from model_forge.core.jobs import JobManager


class JobsPage(QWidget):
    def __init__(self, manager: JobManager) -> None:
        super().__init__()
        self._manager = manager
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        heading = QLabel("Background jobs")
        heading.setStyleSheet("font-size: 22px; font-weight: 600;")
        self.listing = QListWidget()
        self.cancel_button = QPushButton("Cancel selected job")
        self.cancel_button.clicked.connect(self.cancel_selected)
        manager.jobs_changed.connect(self.refresh)
        manager.job_progress.connect(self._on_progress)
        manager.job_failed.connect(self._on_failed)
        manager.job_succeeded.connect(lambda *_: self.refresh())
        manager.job_cancelled.connect(lambda *_: self.refresh())
        layout.addWidget(heading)
        layout.addWidget(QLabel("Imports and other long-running tasks run outside the interface thread."))
        layout.addWidget(self.listing, 1)
        layout.addWidget(self.cancel_button)
        self.refresh()

    def refresh(self) -> None:
        selected = self.listing.currentItem()
        selected_id = selected.data(32) if selected else None
        self.listing.clear()
        for job in self._manager.snapshots():
            from PySide6.QtWidgets import QListWidgetItem
            item = QListWidgetItem(f"{job.name}  |  {job.state}  |  {job.job_id[:8]}")
            item.setData(32, job.job_id)
            self.listing.addItem(item)
            if job.job_id == selected_id:
                self.listing.setCurrentItem(item)

    def cancel_selected(self) -> None:
        item = self.listing.currentItem()
        if item is not None:
            self._manager.cancel(item.data(32))

    def _on_progress(self, job_id: str, percent: int, message: str) -> None:
        self.refresh()

    def _on_failed(self, job_id: str, details: str) -> None:
        self.refresh()
