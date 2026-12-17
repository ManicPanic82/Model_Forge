from PySide6.QtCore import QThreadPool

from model_forge.app.inference_page import InferencePage
from model_forge.core.jobs import JobManager


def test_inference_page_starts_without_loaded_model(qtbot):
    page = InferencePage(JobManager(QThreadPool()))
    qtbot.addWidget(page)

    assert page.bundle_path.placeholderText()
    assert not page.generate_button.isEnabled()
    assert page.max_tokens.value() == 128
    assert page.temperature.value() == 0.8
    assert page.top_p.value() == 0.9


def test_inference_page_invalidates_loaded_model_when_device_changes(qtbot):
    page = InferencePage(JobManager(QThreadPool()))
    qtbot.addWidget(page)
    page.loaded = {"device": "cpu"}
    page.generate_button.setEnabled(True)

    page.device.setCurrentIndex(1)

    assert page.loaded is None
    assert not page.generate_button.isEnabled()
    assert "Load the selected bundle again" in page.model_status.text()


def test_inference_page_invalidates_loaded_model_when_bundle_path_changes(qtbot):
    page = InferencePage(JobManager(QThreadPool()))
    qtbot.addWidget(page)
    page.loaded = {"device": "cpu"}
    page.generate_button.setEnabled(True)

    page.bundle_path.setText("C:/models/another-bundle")

    assert page.loaded is None
    assert not page.generate_button.isEnabled()
