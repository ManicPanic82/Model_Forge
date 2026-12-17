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


def test_new_dataset_import_invalidates_tokenizer_and_downstream_artifacts(tmp_path):
    workspace = WorkspaceState(QSettings(str(tmp_path / "state.ini"), QSettings.Format.IniFormat))
    records = tmp_path / "records.jsonl"
    tokenizer = tmp_path / "tokenizer.json"
    manifest = tmp_path / "tokenizer-manifest.json"
    config = tmp_path / "config.json"
    stream = tmp_path / "train.bin"
    for path in (records, tokenizer, manifest, config, stream):
        path.touch()

    workspace.set_tokenizer(tokenizer, manifest)
    workspace.set_config(config)
    workspace.set_token_stream(tmp_path / "train.jsonl", {"token_stream": stream})
    assert workspace.has("tokenizer_path")
    assert workspace.has("tokenizer_manifest_path")
    assert workspace.has("config_path")
    assert workspace.has("train_token_stream_path")

    workspace.set_dataset_import(records)

    assert workspace.dataset_path == str(records.resolve())
    assert not workspace.has("tokenizer_path")
    assert not workspace.has("tokenizer_manifest_path")
    assert not workspace.has("config_path")
    assert not workspace.has("train_token_stream_path")



def test_preparing_a_different_dataset_invalidates_tokenizer_and_config(tmp_path):
    workspace = WorkspaceState(QSettings(str(tmp_path / "state.ini"), QSettings.Format.IniFormat))
    old_manifest = tmp_path / "old-manifest.json"
    new_manifest = tmp_path / "new-manifest.json"
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer_manifest = tmp_path / "tokenizer-manifest.json"
    config = tmp_path / "config.json"
    for path in (old_manifest, new_manifest, tokenizer, tokenizer_manifest, config):
        path.touch()

    workspace.set_prepared_dataset({"manifest_path": old_manifest, "split_paths": {}})
    workspace.set_tokenizer(tokenizer, tokenizer_manifest)
    workspace.set_config(config)
    assert workspace.has("tokenizer_path")
    assert workspace.has("config_path")

    workspace.set_prepared_dataset({"manifest_path": new_manifest, "split_paths": {}})

    assert workspace.dataset_path == str(new_manifest.resolve())
    assert not workspace.has("tokenizer_path")
    assert not workspace.has("tokenizer_manifest_path")
    assert not workspace.has("config_path")



def test_new_dataset_import_invalidates_finetuning_adapter_artifacts(tmp_path):
    settings = QSettings(str(tmp_path / "finetune-invalidation.ini"), QSettings.Format.IniFormat)
    workspace = WorkspaceState(settings)
    old_run = tmp_path / "old-run"
    old_run.mkdir()
    adapter = old_run / "adapter"
    adapter.mkdir()
    manifest = old_run / "manifest.json"
    manifest.touch()
    workspace.set_finetuning_run({
        "run_dir": old_run,
        "adapter_dir": adapter,
        "manifest_path": manifest,
    })

    workspace.set_dataset_import(tmp_path / "new-records.jsonl")

    assert workspace.fine_tuning_run_path == ""
    assert workspace.adapter_path == ""
    assert workspace.fine_tuning_manifest_path == ""


def test_prepared_dataset_replacement_invalidates_finetuning_adapter(tmp_path):
    settings = QSettings(str(tmp_path / "finetune-replacement.ini"), QSettings.Format.IniFormat)
    workspace = WorkspaceState(settings)
    old_manifest = tmp_path / "old-manifest.json"
    new_manifest = tmp_path / "new-manifest.json"
    old_manifest.touch()
    new_manifest.touch()
    old_train = tmp_path / "old-train.jsonl"
    new_train = tmp_path / "new-train.jsonl"
    old_train.touch()
    new_train.touch()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    adapter = run_dir / "adapter"
    adapter.mkdir()
    fine_manifest = run_dir / "manifest.json"
    fine_manifest.touch()

    workspace.set_prepared_dataset({"manifest_path": old_manifest, "split_paths": {"train": old_train}})
    workspace.set_finetuning_run({"run_dir": run_dir, "adapter_dir": adapter, "manifest_path": fine_manifest})
    workspace.set_prepared_dataset({"manifest_path": new_manifest, "split_paths": {"train": new_train}})

    assert workspace.adapter_path == ""
    assert workspace.fine_tuning_run_path == ""


def test_workspace_stores_finetuning_run_artifacts(tmp_path):
    settings = QSettings(str(tmp_path / "finetune-run.ini"), QSettings.Format.IniFormat)
    workspace = WorkspaceState(settings)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    adapter = run_dir / "adapter"
    adapter.mkdir()
    manifest = run_dir / "manifest.json"
    manifest.touch()

    workspace.set_finetuning_run({
        "run_dir": run_dir,
        "adapter_dir": adapter,
        "manifest_path": manifest,
    })

    assert workspace.fine_tuning_run_path == str(run_dir.resolve())
    assert workspace.adapter_path == str(adapter.resolve())
    assert workspace.fine_tuning_manifest_path == str(manifest.resolve())
