"""Small dependency-free loss chart used by the Live Optimisation Timeline."""
from __future__ import annotations

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget


class LossChart(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.training: list[float] = []
        self.validation: list[float] = []
        self.setMinimumHeight(220)

    def set_series(self, training: list[float], validation: list[float] | None = None) -> None:
        self.training = [float(value) for value in training if value is not None]
        self.validation = [float(value) for value in (validation or []) if value is not None]
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt override
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(52, 16, -18, -34)
        painter.fillRect(self.rect(), self.palette().base())
        painter.setPen(self.palette().mid().color())
        painter.drawRect(rect)

        values = self.training + self.validation
        if not values:
            painter.setPen(self.palette().text().color())
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Training loss will appear here")
            painter.end()
            return

        low = min(values)
        high = max(values)
        spread = max(high - low, 0.05)
        low = max(0.0, low - spread * 0.08)
        high = high + spread * 0.08
        for tick in range(5):
            y = rect.bottom() - rect.height() * tick / 4
            painter.setPen(QPen(self.palette().mid().color(), 1, Qt.PenStyle.DotLine))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            value = low + (high - low) * tick / 4
            painter.setPen(self.palette().text().color())
            painter.drawText(4, int(y - 8), 42, 16, Qt.AlignmentFlag.AlignRight, f"{value:.3f}")

        def draw_series(series: list[float], color: QColor) -> None:
            if not series:
                return
            path = QPainterPath()
            denominator = max(1, len(series) - 1)
            for index, value in enumerate(series):
                x = rect.left() + rect.width() * index / denominator
                y = rect.bottom() - (value - low) / max(1e-9, high - low) * rect.height()
                if index == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            painter.setPen(QPen(color, 2.2))
            painter.drawPath(path)

        draw_series(self.training, QColor("#3b82f6"))
        draw_series(self.validation, QColor("#f59e0b"))
        painter.setPen(self.palette().text().color())
        painter.drawText(rect.left(), self.height() - 8, "Training steps")
        painter.drawText(rect.right() - 120, 14, f"{len(self.training)} training samples")
        painter.end()
