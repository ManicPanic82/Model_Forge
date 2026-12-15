"""Application entry point."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from model_forge.app.window import MainWindow


def main() -> int:
    """Create and run the Model Forge desktop application."""
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Model Forge")
    app.setOrganizationName("ManicPanic82")
    app.setApplicationVersion("0.1.0")

    window = MainWindow()
    window.show()
    return app.exec()
