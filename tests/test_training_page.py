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


def test_training_page_uses_settings_outputs_and_unique_run_folder(qtbot, tmp_path, monkeypatch):
    from pathlib import Path

    from PySide6.QtCore import QSettings
    from model_forge.core.settings import AppPaths, SettingsStore

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    outputs = tmp_path / "outputs"
    SettingsStore(settings).save_paths(AppPaths(
        workspace=tmp_path / "workspace",
        model_cache=tmp_path / "models",
        dataset_cache=tmp_path / "datasets",
        outputs=outputs,
    ))
    monkeypatch.setattr("model_forge.app.training_page.SettingsStore", lambda: SettingsStore(settings))
    (outputs / "runs" / "Forge-001").mkdir(parents=True)
    page = TrainingPage(JobManager())
    qtbot.addWidget(page)

    assert Path(page.output_path.text()) == outputs / "runs" / "Forge-002"
    assert not Path(page.output_path.text()).exists()


def test_training_page_blocks_mixed_precision_on_cpu(qtbot, tmp_path):
    from model_forge.models.config import ModelConfig

    config_path = tmp_path / "config.json"
    ModelConfig().save(config_path)
    page = TrainingPage(JobManager())
    qtbot.addWidget(page)

    page.config_path.setText(str(config_path))
    page.device.setCurrentText("CPU")
    page.precision.setCurrentText("FP16 (CUDA)")

    assert page.start_button.isEnabled() is False
    assert "only supported on CUDA" in page.preflight_summary.text()


def test_training_page_warns_when_output_folder_contains_training_state(qtbot, tmp_path):
    from model_forge.models.config import ModelConfig

    config_path = tmp_path / "config.json"
    ModelConfig().save(config_path)
    output = tmp_path / "Forge-001"
    output.mkdir()
    (output / "metrics.jsonl").write_text("", encoding="utf-8")

    page = TrainingPage(JobManager())
    qtbot.addWidget(page)
    page.config_path.setText(str(config_path))
    page.output_path.setText(str(output))

    assert page.start_button.isEnabled() is False
    assert "already contains training state" in page.preflight_summary.text()
