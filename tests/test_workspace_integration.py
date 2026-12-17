from PySide6.QtCore import QSettings, QThreadPool

from model_forge.app.training_page import TrainingPage
from model_forge.app.workspace_state import WorkspaceState
from model_forge.core.jobs import JobManager


def test_training_page_autofills_artifacts_published_after_construction(qtbot, tmp_path):
    workspace = WorkspaceState(QSettings(str(tmp_path / "workspace.ini"), QSettings.Format.IniFormat))
    page = TrainingPage(JobManager(QThreadPool()), workspace)
    qtbot.addWidget(page)

    config = tmp_path / "config.json"
    train = tmp_path / "train.bin"
    validation = tmp_path / "validation.bin"
    config.touch()
    train.touch()
    validation.touch()

    workspace.set_config(config)
    workspace.set_token_stream(tmp_path / "train.jsonl", {"token_stream": train})
    workspace.set_token_stream(tmp_path / "validation.jsonl", {"token_stream": validation})

    assert page.config_path.text() == str(config.resolve())
    assert page.token_path.text() == str(train.resolve())
    assert page.validation_path.text() == str(validation.resolve())


def test_new_tokenizer_invalidates_bound_config_and_encoded_streams(tmp_path):
    workspace = WorkspaceState(QSettings(str(tmp_path / "workspace.ini"), QSettings.Format.IniFormat))
    config = tmp_path / "config.json"
    tokenizer = tmp_path / "tokenizer.json"
    manifest = tmp_path / "manifest.json"
    train = tmp_path / "train.bin"
    for path in (config, tokenizer, manifest, train):
        path.touch()

    workspace.set_config(config)
    workspace.set_token_stream(tmp_path / "train.jsonl", {"token_stream": train})
    assert workspace.has("config_path")
    assert workspace.has("train_token_stream_path")

    workspace.set_tokenizer(tokenizer, manifest)

    assert not workspace.has("config_path")
    assert not workspace.has("train_token_stream_path")
