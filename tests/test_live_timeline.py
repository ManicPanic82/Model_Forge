from model_forge.app.live_timeline_page import LiveTimelinePage
from model_forge.core.jobs import JobManager


def test_live_timeline_displays_real_training_events(qtbot):
    page = LiveTimelinePage(JobManager())
    qtbot.addWidget(page)
    page._on_started("job-1", "Scratch training: Forge-001")
    page._on_progress("job-1", 25, "Step 25/100 | loss 2.3456 | validation loss 2.1000")
    assert page.step.text() == "Step: 25 / 100"
    assert page.loss.text() == "Training loss: 2.3456"
    assert page.validation.text() == "Validation loss: 2.1000"
    assert page.chart.training == [2.3456]
    assert page.chart.validation == [2.1]
    assert "STEP 25/100" in page.events.toPlainText()


def test_live_timeline_ignores_unrelated_jobs(qtbot):
    page = LiveTimelinePage(JobManager())
    qtbot.addWidget(page)
    page._on_started("job-other", "Train tokenizer: dataset")
    assert page._active_job_id is None
