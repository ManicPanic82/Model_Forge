from PySide6.QtCore import QThreadPool

from model_forge.app.architecture_page import ArchitecturePage
from model_forge.app.dataset_page import DatasetPage
from model_forge.app.tokenizer_page import TokenizerPage
from model_forge.app.training_page import TrainingPage
from model_forge.app.workspace_state import WorkspaceState
from model_forge.core.jobs import JobManager


def test_dataset_page_formats_preparation_result_with_real_line_breaks(qtbot, tmp_path):
    page = DatasetPage(JobManager(QThreadPool()))
    qtbot.addWidget(page)

    navigations = []
    page.navigation_requested.connect(navigations.append)
    split_paths = {}
    for name in ("train", "validation", "test", "invalid"):
        split_path = tmp_path / f"{name}.jsonl"
        split_path.write_text("", encoding="utf-8")
        split_paths[name] = split_path
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        __import__("json").dumps({
            "source_path": "C:/datasets/source.jsonl",
            "source_sha256": "source-digest",
            "source_license": ["cc-by-sa-3.0", "gfdl"],
            "seed": 42,
            "deduplication": {"enabled": True},
            "ratios": {"train": 0.8, "validation": 0.1, "test": 0.1},
            "splits": {
                name: {"sha256": f"{name}-digest"}
                for name in ("train", "validation", "test")
            },
            "invalid_file": {"path": "invalid.jsonl"},
        }),
        encoding="utf-8",
    )
    page._on_success(
        "job-1",
        {
            "split_paths": {name: split_paths[name] for name in ("train", "validation", "test")},
            "dataset_id": "prepared-sample",
            "counts": {"train": 80, "validation": 10, "test": 10, "invalid": 0},
            "duplicates_removed": 3,
            "source_records": 93,
            "manifest_path": manifest_path,
        },
    )

    report = page.preview.toPlainText()
    assert "Preparation complete\nDataset: prepared-sample" in report
    assert "Train: 80 | Validation: 10 | Test: 10" in report
    assert "Source SHA-256: source-digest" in report
    assert "Licence metadata: [\"cc-by-sa-3.0\", \"gfdl\"]" in report
    assert "Split ratios: train 80% / validation 10% / test 10%" in report
    assert "Train SHA-256: train-digest" in report
    assert "training split is the input for Tokenizer Studio" in report
    assert all(button.isEnabled() for button in page.split_buttons.values())
    assert not page.next_step_button.isHidden()
    assert page.next_step_button.text() == "Open Tokenizer Studio"
    assert navigations == ["Tokenizer Studio"]
    assert "\\n" not in report


def test_architecture_page_starts_with_valid_forge_001_configuration(qtbot):
    page = ArchitecturePage()
    qtbot.addWidget(page)

    config = page.current_config()
    assert config.validate() == []
    assert config.vocab_size == 8192
    assert page.report.toPlainText().find("Parameters: 9,261,120") >= 0


def test_tokenizer_page_displays_tokenizer_completion(qtbot):
    page = TokenizerPage(JobManager(QThreadPool()))
    qtbot.addWidget(page)
    page._tokenizer_job_id = "tokenizer-job"
    navigations = []
    page.navigation_requested.connect(navigations.append)

    page._on_success(
        "tokenizer-job",
        {
            "tokenizer_path": "C:/tokenizer/tokenizer.json",
            "manifest_path": "C:/tokenizer/manifest.json",
            "vocab_size": 8192,
        },
    )

    report = page.report.toPlainText()
    assert "Tokenizer training complete" in report
    assert "Vocabulary: 8,192" in report
    assert "C:/tokenizer/tokenizer.json" in report
    assert not page.next_step_button.isHidden()
    assert page.next_step_button.text() == "Open Architecture Studio"
    assert navigations == ["Architecture Studio"]



def test_tokenizer_page_selects_tokenizer_file_and_validates_before_queueing(
    qtbot, tmp_path, monkeypatch
):
    import hashlib
    import json

    from PySide6.QtWidgets import QFileDialog

    tokenizer_dir = tmp_path / "trained-tokenizer"
    tokenizer_dir.mkdir()
    tokenizer_json = tokenizer_dir / "tokenizer.json"
    tokenizer_json.write_text('{"model": {}}', encoding="utf-8")
    digest = hashlib.sha256(tokenizer_json.read_bytes()).hexdigest()
    (tokenizer_dir / "manifest.json").write_text(
        json.dumps({"actual_vocab_size": 8192, "tokenizer_sha256": digest}),
        encoding="utf-8",
    )
    dataset = tmp_path / "train.jsonl"
    dataset.write_text('{"text": "hello"}\\n', encoding="utf-8")

    class FakeJobs:
        def __init__(self):
            from PySide6.QtCore import QObject, Signal

            class Signals(QObject):
                job_succeeded = Signal(str, object)
                job_failed = Signal(str, str)

            self.signals = Signals()
            self.job_succeeded = self.signals.job_succeeded
            self.job_failed = self.signals.job_failed
            self.submitted = []

        def submit(self, name, operation):
            self.submitted.append((name, operation))
            return "stream-job"

    jobs = FakeJobs()
    page = TokenizerPage(jobs)
    qtbot.addWidget(page)
    page.source.setText(str(dataset))
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (str(tokenizer_json), "Model Forge tokenizer (tokenizer.json)"),
    )

    page.start_token_stream()

    assert len(jobs.submitted) == 1
    assert "Tokenizer verified" in page.report.toPlainText()
    assert f"Tokenizer directory: {tokenizer_dir}" in page.report.toPlainText()
    assert "Vocabulary: 8,192" in page.report.toPlainText()


def test_tokenizer_page_rejects_invalid_tokenizer_before_queueing(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    dataset = tmp_path / "train.jsonl"
    dataset.write_text('{"text": "hello"}\\n', encoding="utf-8")
    wrong_file = tmp_path / "wrong.json"
    wrong_file.write_text("{}", encoding="utf-8")

    class FakeJobs:
        def __init__(self):
            from PySide6.QtCore import QObject, Signal

            class Signals(QObject):
                job_succeeded = Signal(str, object)
                job_failed = Signal(str, str)

            self.signals = Signals()
            self.job_succeeded = self.signals.job_succeeded
            self.job_failed = self.signals.job_failed
            self.submitted = []

        def submit(self, name, operation):
            self.submitted.append((name, operation))
            return "stream-job"

    jobs = FakeJobs()
    page = TokenizerPage(jobs)
    qtbot.addWidget(page)
    page.source.setText(str(dataset))
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (str(wrong_file), "JSON (*.json)"),
    )

    page.start_token_stream()

    assert jobs.submitted == []
    assert "Select the tokenizer.json file itself" in page.report.toPlainText()


def test_dataset_inspection_populates_schema_and_sample_tables(qtbot, tmp_path):
    source = tmp_path / "sample.csv"
    source.write_text("prompt,response\nhello,world\n", encoding="utf-8")
    page = DatasetPage(JobManager(QThreadPool()))
    qtbot.addWidget(page)
    page.path_edit.setText(str(source))

    page.inspect()

    assert page.schema_table.rowCount() == 2
    assert page.schema_table.item(0, 0).text() == "prompt"
    assert page.schema_table.item(1, 0).text() == "response"
    assert page.sample_table.rowCount() == 1
    assert page.sample_table.item(0, 0).text() == "hello"
    assert page.sample_table.item(0, 1).text() == "world"
    assert "Format: CSV" in page.preview.toPlainText()


def test_architecture_save_advances_to_tokenizer_studio(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    page = ArchitecturePage()
    qtbot.addWidget(page)
    navigations = []
    page.navigation_requested.connect(navigations.append)
    target = tmp_path / "config.json"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName",
        lambda *args, **kwargs: (str(target), "JSON (*.json)"),
    )
    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: None)

    page.save_config()

    assert target.is_file()
    assert navigations == ["Tokenizer Studio"]



def test_tokenizer_page_clears_automatically_selected_stale_dataset(qtbot, tmp_path):
    from PySide6.QtCore import QSettings
    from model_forge.app.workspace_state import WorkspaceState

    settings = QSettings(str(tmp_path / "workspace.ini"), QSettings.Format.IniFormat)
    workspace = WorkspaceState(settings)
    old_split = tmp_path / "old-train.jsonl"
    old_split.write_text('{"text": "old"}\\n', encoding="utf-8")
    workspace.set_prepared_dataset({
        "manifest_path": tmp_path / "old-manifest.json",
        "split_paths": {"train": old_split},
    })
    page = TokenizerPage(JobManager(QThreadPool()), workspace=workspace)
    qtbot.addWidget(page)
    assert page.source.text() == str(old_split.resolve())

    workspace.set_dataset_import(tmp_path / "new-records.jsonl")

    assert page.source.text() == "No training split selected"
    assert page._auto_source_path == ""


def test_architecture_page_clears_stale_tokenizer_binding(qtbot, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PySide6.QtCore import QSettings
    from model_forge.app.workspace_state import WorkspaceState
    import model_forge.app.architecture_page as architecture_module

    settings = QSettings(str(tmp_path / "workspace.ini"), QSettings.Format.IniFormat)
    workspace = WorkspaceState(settings)
    tokenizer = tmp_path / "tokenizer.json"
    manifest = tmp_path / "manifest.json"
    tokenizer.touch()
    manifest.touch()
    page = ArchitecturePage(workspace)
    qtbot.addWidget(page)
    monkeypatch.setattr(
        architecture_module, "config_for_tokenizer",
        lambda config, path: SimpleNamespace(tokenizer_sha256="abc123", vocab_size=16384),
    )
    page._sync_latest_tokenizer = page._sync_latest_tokenizer
    workspace.set_tokenizer(tokenizer, manifest)
    assert page.current_config().tokenizer_sha256 == "abc123"
    assert page.vocab.value() == 16384

    workspace.set_dataset_import(tmp_path / "new-records.jsonl")

    assert page.current_config().tokenizer_sha256 is None
    assert page.vocab.value() == 8192


def test_training_page_tracks_workspace_artifacts_and_clears_stale_autofill(qtbot, tmp_path):
    from PySide6.QtCore import QSettings

    settings = QSettings(str(tmp_path / "workspace.ini"), QSettings.Format.IniFormat)
    workspace = WorkspaceState(settings)
    page = TrainingPage(JobManager(QThreadPool()), workspace)
    qtbot.addWidget(page)

    config = tmp_path / "config.json"
    train_stream = tmp_path / "train.bin"
    validation_stream = tmp_path / "validation.bin"
    for path in (config, train_stream, validation_stream):
        path.touch()

    workspace.set_config(config)
    workspace.set_token_stream("train.jsonl", {"token_stream": str(train_stream)})
    workspace.set_token_stream("validation.jsonl", {"token_stream": str(validation_stream)})

    assert page.config_path.text() == str(config.resolve())
    assert page.token_path.text() == str(train_stream.resolve())
    assert page.validation_path.text() == str(validation_stream.resolve())

    workspace.set_dataset_import(tmp_path / "replacement-records.jsonl")

    assert page.config_path.text() == ""
    assert page.token_path.text() == ""
    assert page.validation_path.text() == ""


def test_training_page_preserves_manual_input_when_workspace_changes(qtbot, tmp_path):
    from PySide6.QtCore import QSettings

    settings = QSettings(str(tmp_path / "workspace-manual.ini"), QSettings.Format.IniFormat)
    workspace = WorkspaceState(settings)
    page = TrainingPage(JobManager(QThreadPool()), workspace)
    qtbot.addWidget(page)

    manual_config = tmp_path / "manual-config.json"
    manual_config.touch()
    page.config_path.setText(str(manual_config))
    workspace.set_dataset_import(tmp_path / "new-records.jsonl")

    assert page.config_path.text() == str(manual_config)



def test_tokenizer_page_switches_workspace_splits_and_gates_training_navigation(qtbot, tmp_path):
    from PySide6.QtCore import QSettings

    workspace = WorkspaceState(QSettings(str(tmp_path / "tokenizer-workspace.ini"), QSettings.Format.IniFormat))
    train = tmp_path / "arbitrary-a.jsonl"
    validation = tmp_path / "arbitrary-b.jsonl"
    manifest = tmp_path / "prepared-manifest.json"
    for path in (train, validation, manifest):
        path.write_text("{}", encoding="utf-8")
    workspace.set_prepared_dataset({
        "manifest_path": manifest,
        "split_paths": {"train": train, "validation": validation},
    })
    page = TokenizerPage(JobManager(QThreadPool()), workspace=workspace)
    qtbot.addWidget(page)

    assert page.source.text() == str(train.resolve())
    assert page.use_train_button.isEnabled()
    assert page.use_validation_button.isEnabled()
    page.use_workspace_split("validation")
    assert page.source.text() == str(validation.resolve())
    page.use_workspace_split("train")
    assert page.source.text() == str(train.resolve())

    stream = tmp_path / "train.bin"
    stream.touch()
    navigations = []
    page.navigation_requested.connect(navigations.append)
    page._stream_job_id = "train-stream"
    page._stream_source_path = str(train.resolve())
    page._on_success("train-stream", {
        "token_stream": str(stream),
        "token_count": 1234,
        "vocab_size": 8192,
        "metadata_path": str(tmp_path / "train-metadata.json"),
    })

    assert workspace.train_token_stream_path == str(stream.resolve())
    assert page.source.text() == str(validation.resolve())
    assert page.next_step_button.text() == "Prepare validation token stream"
    assert navigations == []

    validation_stream = tmp_path / "validation.bin"
    validation_stream.touch()
    page._stream_job_id = "validation-stream"
    page._stream_source_path = str(validation.resolve())
    page._on_success("validation-stream", {
        "token_stream": str(validation_stream),
        "token_count": 100,
        "vocab_size": 8192,
        "metadata_path": str(tmp_path / "validation-metadata.json"),
    })
    assert workspace.validation_token_stream_path == str(validation_stream.resolve())
    assert page.next_step_button.text() == "Open Training Studio"
    assert navigations == ["Training Studio"]


def test_tokenizer_manual_source_is_not_overwritten_by_workspace_changes(qtbot, tmp_path):
    from PySide6.QtCore import QSettings

    workspace = WorkspaceState(QSettings(str(tmp_path / "manual-source.ini"), QSettings.Format.IniFormat))
    train = tmp_path / "train.jsonl"
    manual = tmp_path / "manual.jsonl"
    manifest = tmp_path / "manifest.json"
    for path in (train, manual, manifest):
        path.touch()
    workspace.set_prepared_dataset({"manifest_path": manifest, "split_paths": {"train": train}})
    page = TokenizerPage(JobManager(QThreadPool()), workspace=workspace)
    qtbot.addWidget(page)

    page.source.setText(str(manual.resolve()))
    page._manual_source = True
    replacement_manifest = tmp_path / "replacement-manifest.json"
    replacement_manifest.touch()
    replacement_train = tmp_path / "replacement-train.jsonl"
    replacement_train.touch()
    workspace.set_prepared_dataset({
        "manifest_path": replacement_manifest,
        "split_paths": {"train": replacement_train},
    })

    assert page.source.text() == str(manual.resolve())



def test_tokenizer_training_rejects_workspace_validation_split(qtbot, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QMessageBox

    workspace = WorkspaceState(QSettings(str(tmp_path / "reject-validation.ini"), QSettings.Format.IniFormat))
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    manifest = tmp_path / "dataset-manifest.json"
    for path in (train, validation, manifest):
        path.touch()
    workspace.set_prepared_dataset({
        "manifest_path": manifest,
        "split_paths": {"train": train, "validation": validation},
    })
    page = TokenizerPage(JobManager(QThreadPool()), workspace=workspace)
    qtbot.addWidget(page)
    page.use_workspace_split("validation")
    submitted = []
    page._jobs.submit = lambda *args, **kwargs: submitted.append(args)
    messages = []
    monkeypatch.setattr(QMessageBox, "information", lambda *args: messages.append(args))

    page.start_training()

    assert not submitted
    assert messages
    assert "training split" in messages[0][2].lower()



def test_tokenizer_page_resumes_on_pending_validation_split(qtbot, tmp_path):
    from PySide6.QtCore import QSettings

    workspace = WorkspaceState(QSettings(str(tmp_path / "resume-validation.ini"), QSettings.Format.IniFormat))
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    manifest = tmp_path / "manifest.json"
    train_stream = tmp_path / "train.bin"
    for path in (train, validation, manifest, train_stream):
        path.touch()
    workspace.set_prepared_dataset({
        "manifest_path": manifest,
        "split_paths": {"train": train, "validation": validation},
    })
    workspace.set_token_stream(train, {"token_stream": train_stream})

    page = TokenizerPage(JobManager(QThreadPool()), workspace=workspace)
    qtbot.addWidget(page)

    assert page.source.text() == str(validation.resolve())
    assert page.use_validation_button.isEnabled()
