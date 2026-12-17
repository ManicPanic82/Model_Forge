from PySide6.QtCore import QThreadPool

from model_forge.app.live_timeline_page import LiveTimelinePage
from model_forge.core.jobs import JobManager


def test_live_timeline_event_stream_can_pause_autoscroll(qtbot):
    page = LiveTimelinePage(JobManager(QThreadPool()))
    qtbot.addWidget(page)

    page._append_event("first event")
    page.auto_scroll_events.setChecked(False)
    page._append_event("second event")

    assert "first event" in page.events.toPlainText()
    assert "second event" in page.events.toPlainText()


def test_live_timeline_exposes_chart_follow_and_log_controls(qtbot):
    page = LiveTimelinePage(JobManager(QThreadPool()))
    qtbot.addWidget(page)

    assert page.follow_latest.isChecked()
    page.log_scale.setChecked(True)
    assert page.chart.log_scale is True
    page.follow_latest.setChecked(False)
    assert page.follow_latest.isChecked() is False
