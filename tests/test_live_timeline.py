import json

from model_forge.app.live_timeline_page import LiveTimelinePage
from model_forge.app.loss_chart import LossChart
from model_forge.core.jobs import JobManager


def test_live_timeline_displays_structured_training_metrics(qtbot):
    page = LiveTimelinePage(JobManager())
    qtbot.addWidget(page)
    page._on_started("job-1", "Scratch training: Forge-001")
    metrics = {
        "step": 25, "total_steps": 100, "train_loss": 2.3456,
        "validation_loss": 2.1, "tokens_per_second": 125.5,
        "step_seconds": 0.8, "elapsed_seconds": 20.0,
        "eta_seconds": 60.0, "gradient_norm": 0.75,
        "gpu_memory_allocated_bytes": 1024 ** 3,
        "gpu_peak_memory_allocated_bytes": 1_500_000_000,
    }
    page._on_progress("job-1", 25, "METRICS " + json.dumps(metrics))
    assert page.step.text() == "Step: 25 / 100"
    assert page.loss.text() == "Training loss: 2.3456"
    assert page.validation.text() == "Validation loss: 2.1000"
    assert page.throughput.text() == "Throughput: 125.5 tok/s"
    assert page.elapsed.text() == "Elapsed: 00:20"
    assert page.eta.text() == "ETA: 01:00"
    assert page.gradient.text() == "Gradient norm: 0.7500"
    assert page.gpu_memory.text() == "GPU memory: 1.00 GiB allocated"
    assert page.chart.training == [2.3456]
    assert page.chart.validation == [2.1]
    assert page.chart.training_steps == [25]
    assert page.chart.validation_steps == [25]
    assert "STEP 25/100" in page.events.toPlainText()


def test_live_timeline_ignores_unrelated_jobs(qtbot):
    page = LiveTimelinePage(JobManager())
    qtbot.addWidget(page)
    page._on_started("job-other", "Train tokenizer: dataset")
    assert page._active_job_id is None


def test_loss_chart_keeps_sparse_validation_step_coordinates(qtbot):
    chart = LossChart()
    qtbot.addWidget(chart)
    chart.set_series(
        [3.0, 2.0, 1.5, 1.0],
        [2.2, 1.7],
        [1, 2, 3, 4],
        [2, 4],
    )
    assert chart.training_steps == [1, 2, 3, 4]
    assert chart.validation_steps == [2, 4]
    assert chart.validation == [2.2, 1.7]


def test_live_timeline_caps_plot_history(qtbot):
    page = LiveTimelinePage(JobManager())
    qtbot.addWidget(page)
    page._on_started("job-1", "Scratch training: long run")
    for step in range(page.MAX_PLOT_POINTS + 25):
        page._on_progress("job-1", 0, "METRICS " + json.dumps({
            "step": step + 1,
            "total_steps": page.MAX_PLOT_POINTS + 25,
            "train_loss": 3.0,
        }))
    assert len(page._training_losses) == page.MAX_PLOT_POINTS
    assert page._training_steps[0] == 26
    assert page._training_steps[-1] == page.MAX_PLOT_POINTS + 25


def test_loss_chart_ignores_non_finite_values_and_keeps_coordinates(qtbot):
    chart = LossChart()
    qtbot.addWidget(chart)
    chart.set_series(
        [3.0, float("nan"), 1.0, float("inf")],
        [float("-inf"), 2.0],
        [10, 20, 30, 40],
        [15, 25],
    )
    assert chart.training == [3.0, 1.0]
    assert chart.training_steps == [10, 30]
    assert chart.validation == [2.0]
    assert chart.validation_steps == [25]
