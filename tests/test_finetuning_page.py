import json

from PySide6.QtCore import QSettings, QThreadPool

from model_forge.app.finetuning_page import FineTuningPage
from model_forge.app.workspace_state import WorkspaceState
from model_forge.core.jobs import JobManager


def test_finetuning_page_uses_workspace_train_validation_and_manifest(qtbot, tmp_path):
    workspace = WorkspaceState(
        QSettings(str(tmp_path / "fine-tuning-page.ini"), QSettings.Format.IniFormat)
    )
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    test = tmp_path / "test.jsonl"
    manifest = tmp_path / "prepared-manifest.json"
    for path in (train, validation, test):
        path.write_text('{"messages":[{"role":"assistant","content":"sample"}]}\n', encoding="utf-8")
    manifest.write_text(json.dumps({
        "splits": {
            "train": {"path": "train.jsonl"},
            "validation": {"path": "validation.jsonl"},
            "test": {"path": "test.jsonl"},
        }
    }), encoding="utf-8")
    workspace.set_prepared_dataset({
        "manifest_path": manifest,
        "split_paths": {"train": train, "validation": validation, "test": test},
    })
    page = FineTuningPage(
        JobManager(QThreadPool()),
        workspace=workspace,
        auto_probe=False,
    )
    qtbot.addWidget(page)
    base = tmp_path / "local-base"
    base.mkdir()
    page.base_model_input.setText(str(base))
    page.output_dir_input.setText(str(tmp_path / "sft-output"))

    config = page.build_config()

    assert config.train_dataset == train.resolve()
    assert config.validation_dataset == validation.resolve()
    assert config.dataset_manifest_path == manifest.resolve()
    assert config.validate() == []
