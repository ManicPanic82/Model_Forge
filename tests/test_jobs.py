import threading
import time

from PySide6.QtCore import QThreadPool

from model_forge.core.jobs import JobManager


def test_job_manager_runs_and_reports_success(qtbot):
    pool = QThreadPool()
    pool.setMaxThreadCount(1)
    manager = JobManager(pool)

    with qtbot.waitSignal(manager.job_succeeded, timeout=3000) as blocker:
        manager.submit("unit test", lambda cancel, progress: {"answer": 42})

    assert blocker.args[1] == {"answer": 42}
    assert manager.snapshots()[0].state == "succeeded"


def test_job_manager_reports_exceptions(qtbot):
    manager = JobManager(QThreadPool())

    def fail(cancel, progress):
        raise RuntimeError("expected failure")

    with qtbot.waitSignal(manager.job_failed, timeout=3000) as blocker:
        manager.submit("failure test", fail)

    assert "expected failure" in blocker.args[1]
    assert manager.snapshots()[0].state == "failed"


def test_job_manager_can_cancel_queued_work(qtbot):
    pool = QThreadPool()
    pool.setMaxThreadCount(1)
    blocker = threading.Event()
    pool.start(_BlockingRunnable(blocker))
    manager = JobManager(pool)
    cancelled = threading.Event()

    with qtbot.waitSignal(manager.job_cancelled, timeout=3000):
        job_id = manager.submit(
            "cancel test",
            lambda cancel, progress: (cancel.wait(2), cancelled.set()),
        )
        assert manager.cancel(job_id)
    blocker.set()
    assert cancelled.is_set() is False


from PySide6.QtCore import QRunnable


class _BlockingRunnable(QRunnable):
    def __init__(self, event):
        super().__init__()
        self.event = event

    def run(self):
        self.event.wait(2)


def test_job_manager_prunes_old_completed_jobs():
    manager = JobManager(QThreadPool())
    manager._jobs = {
        str(index): (f"job {index}", "succeeded", threading.Event())
        for index in range(205)
    }
    manager._finish("204", "succeeded")
    snapshots = manager.snapshots()
    assert len(snapshots) == 200
    assert snapshots[0].job_id == "5"
    assert snapshots[-1].job_id == "204"
