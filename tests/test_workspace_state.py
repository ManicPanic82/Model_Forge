from PySide6.QtCore import QSettings

from model_forge.app.workspace_state import WorkspaceState


def test_workspace_state_persists_artifact_paths_and_emits_changes(tmp_path):
    settings_path = tmp_path / "settings.ini"
    settings = QSettings(str(settings_path), QSettings.Format.IniFormat)
    workspace = WorkspaceState(settings)
    changes = []
    workspace.changed.connect(lambda: changes.append(True))

    train = tmp_path / "train.jsonl"
    train.write_text('{"text": "sample"}\n', encoding="utf-8")
    validation = tmp_path / "validation.jsonl"
    validation.write_text('{"text": "validation"}\n', encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")

    workspace.set_prepared_dataset({
        "manifest_path": manifest,
        "split_paths": {"train": train, "validation": validation},
    })

    assert workspace.train_split_path == str(train.resolve())
    assert workspace.validation_split_path == str(validation.resolve())
    assert workspace.has("train_split_path")
    assert changes

    reloaded = WorkspaceState(QSettings(str(settings_path), QSettings.Format.IniFormat))
    assert reloaded.train_split_path == str(train.resolve())
    assert reloaded.validation_split_path == str(validation.resolve())


def test_workspace_state_tracks_token_stream_by_source_split(tmp_path):
    workspace = WorkspaceState(QSettings(str(tmp_path / "state.ini"), QSettings.Format.IniFormat))
    train_source = tmp_path / "train.jsonl"
    validation_source = tmp_path / "validation.jsonl"
    train_stream = tmp_path / "train.bin"
    validation_stream = tmp_path / "validation.bin"
    train_stream.touch()
    validation_stream.touch()

    workspace.set_token_stream(train_source, {"token_stream": train_stream})
    workspace.set_token_stream(validation_source, {"token_stream": validation_stream})

    assert workspace.has("train_token_stream_path")
    assert workspace.has("validation_token_stream_path")
    assert workspace.train_token_stream_path == str(train_stream.resolve())
    assert workspace.validation_token_stream_path == str(validation_stream.resolve())
