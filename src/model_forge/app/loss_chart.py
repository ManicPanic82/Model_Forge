"""Small dependency-free loss chart with true training-step coordinates."""
from __future__ import annotations

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget


class LossChart(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.training: list[float] = []
        self.validation: list[float] = []
        self.training_steps: list[int] = []
        self.validation_steps: list[int] = []
        self.setMinimumHeight(220)

    def set_series(
        self,
        training: list[float],
        validation: list[float] | None = None,
        training_steps: list[int] | None = None,
        validation_steps: list[int] | None = None,
    ) -> None:
        self.training = [float(value) for value in training if value is not None]
        self.validation = [float(value) for value in (validation or []) if value is not None]
        self.training_steps = list(training_steps or range(1, len(self.training) + 1))
        self.validation_steps = list(validation_steps or range(1, len(self.validation) + 1))
        if len(self.training_steps) != len(self.training):
            raise ValueError("Training step coordinates must match training loss values.")
        if len(self.validation_steps) != len(self.validation):
            raise ValueError("Validation step coordinates must match validation loss values.")
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt override
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(52, 16, -18, -34)
        painter.fillRect(self.rect(), self.palette().base())
        painter.setPen(self.palette().mid().color())
        painter.drawRect(rect)

        values = self.training + self.validation
        all_steps = self.training_steps + self.validation_steps
        if not values:
            painter.setPen(self.palette().text().color())
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Training loss will appear here")
            painter.end()
            return

        low, high = min(values), max(values)
        spread = max(high - low, 0.05)
        low, high = max(0.0, low - spread * 0.08), high + spread * 0.08
        min_step, max_step = min(all_steps), max(all_steps)
        step_span = max(1, max_step - min_step)
        for tick in range(5):
            y = rect.bottom() - rect.height() * tick / 4
            painter.setPen(QPen(self.palette().mid().color(), 1, Qt.PenStyle.DotLine))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            value = low + (high - low) * tick / 4
            painter.setPen(self.palette().text().color())
            painter.drawText(4, int(y - 8), 42, 16, Qt.AlignmentFlag.AlignRight, f"{value:.3f}")
        for tick in range(5):
            step = min_step + step_span * tick / 4
            x = rect.left() + rect.width() * (step - min_step) / step_span
            painter.setPen(self.palette().text().color())
            painter.drawText(int(x - 22), rect.bottom() + 18, 44, 16,
                             Qt.AlignmentFlag.AlignHCenter, f"{step:.0f}")

        def draw_series(series: list[float], steps: list[int], color: QColor) -> None:
            if not series:
                return
            path = QPainterPath()
            for index, (step, value) in enumerate(zip(steps, series)):
                x = rect.left() + rect.width() * (step - min_step) / step_span
                y = rect.bottom() - (value - low) / max(1e-9, high - low) * rect.height()
                if index == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            painter.setPen(QPen(color, 2.2))
            painter.drawPath(path)

        draw_series(self.training, self.training_steps, QColor("#3b82f6"))
        draw_series(self.validation, self.validation_steps, QColor("#f59e0b"))
        painter.setPen(self.palette().text().color())
        painter.drawText(rect.left(), self.height() - 2, "Optimisation step")
        painter.drawText(rect.right() - 155, 14,
                         f"Train {len(self.training)}  |  Val {len(self.validation)}")
        painter.end()
