"""Small dependency-free loss chart with true training-step coordinates."""
from __future__ import annotations

import math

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
        self.log_scale = False
        self.max_points = 2000
        self.setMinimumHeight(220)

    def set_series(
        self,
        training: list[float],
        validation: list[float] | None = None,
        training_steps: list[int] | None = None,
        validation_steps: list[int] | None = None,
    ) -> None:
        raw_training_steps = list(training_steps or range(1, len(training) + 1))
        raw_validation = list(validation or [])
        raw_validation_steps = list(validation_steps or range(1, len(raw_validation) + 1))
        if len(raw_training_steps) != len(training):
            raise ValueError("Training step coordinates must match training loss values.")
        if len(raw_validation_steps) != len(raw_validation):
            raise ValueError("Validation step coordinates must match validation loss values.")
        training_pairs = [
            (int(step), float(value)) for step, value in zip(raw_training_steps, training)
            if value is not None and math.isfinite(float(value))
        ]
        validation_pairs = [
            (int(step), float(value)) for step, value in zip(raw_validation_steps, raw_validation)
            if value is not None and math.isfinite(float(value))
        ]
        if len(training_pairs) > self.max_points:
            stride = math.ceil(len(training_pairs) / self.max_points)
            training_pairs = training_pairs[::stride]
            if training_pairs[-1][0] != raw_training_steps[-1]:
                training_pairs.append((int(raw_training_steps[-1]), float(training[-1])))
        if len(validation_pairs) > self.max_points:
            stride = math.ceil(len(validation_pairs) / self.max_points)
            validation_pairs = validation_pairs[::stride]
            if validation_pairs[-1][0] != raw_validation_steps[-1]:
                validation_pairs.append((int(raw_validation_steps[-1]), float(raw_validation[-1])))
        self.training_steps = [step for step, _ in training_pairs]
        self.training = [value for _, value in training_pairs]
        self.validation_steps = [step for step, _ in validation_pairs]
        self.validation = [value for _, value in validation_pairs]
        self.update()

    def set_log_scale(self, enabled: bool) -> None:
        self.log_scale = bool(enabled)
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

        if self.log_scale:
            if any(value <= 0 for value in values):
                painter.setPen(self.palette().text().color())
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Log scale requires positive loss values")
                painter.end()
                return
            plotted_values = [math.log10(value) for value in values]
        else:
            plotted_values = values
        low, high = min(plotted_values), max(plotted_values)
        spread = max(high - low, 0.05)
        low, high = low - spread * 0.08, high + spread * 0.08
        min_step, max_step = min(all_steps), max(all_steps)
        step_span = max(1, max_step - min_step)
        for tick in range(5):
            y = rect.bottom() - rect.height() * tick / 4
            painter.setPen(QPen(self.palette().mid().color(), 1, Qt.PenStyle.DotLine))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            value = low + (high - low) * tick / 4
            label_value = 10 ** value if self.log_scale else value
            painter.setPen(self.palette().text().color())
            painter.drawText(4, int(y - 8), 42, 16, Qt.AlignmentFlag.AlignRight, f"{label_value:.3g}")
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
                plotted_value = math.log10(value) if self.log_scale else value
                y = rect.bottom() - (plotted_value - low) / max(1e-9, high - low) * rect.height()
                if index == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            painter.setPen(QPen(color, 2.2))
            painter.drawPath(path)

        draw_series(self.training, self.training_steps, QColor("#3b82f6"))
        # Validation is sampled sparsely at eval intervals: show measurements, not an
        # interpolated continuous line that implies unobserved values.
        validation_color = QColor("#f59e0b")
        painter.setPen(QPen(validation_color, 1.5))
        painter.setBrush(validation_color)
        for step, value in zip(self.validation_steps, self.validation):
            x = rect.left() + rect.width() * (step - min_step) / step_span
            plotted_value = math.log10(value) if self.log_scale else value
            y = rect.bottom() - (plotted_value - low) / max(1e-9, high - low) * rect.height()
            painter.drawEllipse(QPointF(x, y), 4.0, 4.0)
        painter.setPen(self.palette().text().color())
        painter.drawText(rect.left(), self.height() - 2, "Optimisation step")
        painter.drawText(rect.right() - 155, 14,
                         f"Train {len(self.training)}  |  Val {len(self.validation)}")
        painter.end()
