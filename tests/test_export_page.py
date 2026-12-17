from PySide6.QtCore import QSettings

from model_forge.app.export_page import ExportPage
from model_forge.app.workspace_state import WorkspaceState
from model_forge.core.jobs import JobManager


def test_export_page_tracks_workspace_artifacts_without_overwriting_manual_paths(qtbot, tmp_path):
    workspace = WorkspaceState(
        QSettings(str(tmp_path / "workspace.ini"), QSettings.Format.IniFormat)
    )
    run_one = tmp_path / "run-one"
    run_one.mkdir()
    checkpoint_one = run_one / "latest_checkpoint.pt"
    checkpoint_one.write_bytes(b"checkpoint one")
    config_one = tmp_path / "config-one.json"
    config_one.write_text("{}", encoding="utf-8")
    tokenizer_one = tmp_path / "tokenizer-one"
    tokenizer_one.mkdir()

    workspace.set_last_run(run_one)
    workspace.set_config(config_one)
    workspace.set_tokenizer(tokenizer_one, tokenizer_one / "manifest.json")
    assert workspace.last_run_path == str(run_one.resolve())

    page = ExportPage(JobManager(), workspace)
    qtbot.addWidget(page)

    assert page.checkpoint_input.text() == str(checkpoint_one)
    assert page.config_input.text() == str(config_one)
    assert page.tokenizer_input.text() == str(tokenizer_one)

    manual_checkpoint = tmp_path / "manual.pt"
    page.checkpoint_input.setText(str(manual_checkpoint))

    run_two = tmp_path / "run-two"
    run_two.mkdir()
    (run_two / "latest_checkpoint.pt").write_bytes(b"checkpoint two")
    config_two = tmp_path / "config-two.json"
    config_two.write_text("{}", encoding="utf-8")
    tokenizer_two = tmp_path / "tokenizer-two"
    tokenizer_two.mkdir()

    workspace.set_last_run(run_two)
    workspace.set_config(config_two)
    workspace.set_tokenizer(tokenizer_two, tokenizer_two / "manifest.json")

    assert page.checkpoint_input.text() == str(manual_checkpoint)
    assert page.config_input.text() == str(config_two)
    assert page.tokenizer_input.text() == str(tokenizer_two)
