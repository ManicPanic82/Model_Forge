from PySide6.QtWidgets import QLineEdit

from model_forge.app.training_page import TrainingPage
from model_forge.core.jobs import JobManager


def test_training_page_loads_without_importing_torch(qtbot):
    jobs = JobManager()
    page = TrainingPage(jobs)
    qtbot.addWidget(page)
    assert isinstance(page.config_path, QLineEdit)
    assert isinstance(page.token_path, QLineEdit)
    assert page.start_button.isEnabled()
    assert not page.cancel_button.isEnabled()
