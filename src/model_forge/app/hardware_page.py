"""Hardware diagnostics view with background discovery."""

from __future__ import annotations

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QLabel, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

from model_forge.hardware.detector import detect_hardware, format_hardware_report


class HardwareScanWorker(QThread):
    completed = Signal(object)

    def run(self) -> None:
        self.completed.emit(detect_hardware())


class HardwarePage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self._worker: HardwareScanWorker | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(12)

        heading = QLabel("Hardware and runtime diagnostics")
        heading.setStyleSheet("font-size: 22px; font-weight: 600;")
        description = QLabel(
            "Scan CPU, system memory, NVIDIA devices, driver details and optional PyTorch CUDA status. "
            "The scan does not install packages or change GPU settings."
        )
        description.setWordWrap(True)

        self.scan_button = QPushButton("Scan hardware")
        self.scan_button.clicked.connect(self.scan)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setPlaceholderText("Run a scan to inspect this computer.")
        self.output.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)

        layout.addWidget(heading)
        layout.addWidget(description)
        layout.addWidget(self.scan_button)
        layout.addWidget(self.output, 1)

    def scan(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self.scan_button.setEnabled(False)
        self.scan_button.setText("Scanning...")
        self.output.setPlainText("Collecting hardware information...")
        self._worker = HardwareScanWorker(self)
        self._worker.completed.connect(self._show_report)
        self._worker.finished.connect(self._scan_finished)
        self._worker.start()

    def _show_report(self, report: object) -> None:
        self.output.setPlainText(format_hardware_report(report))

    def _scan_finished(self) -> None:
        self.scan_button.setEnabled(True)
        self.scan_button.setText("Scan again")
