from PySide6.QtCore import QThreadPool

from model_forge.app.architecture_page import ArchitecturePage
from model_forge.app.dataset_page import DatasetPage
from model_forge.app.tokenizer_page import TokenizerPage
from model_forge.core.jobs import JobManager


def test_dataset_page_formats_preparation_result_with_real_line_breaks(qtbot, tmp_path):
    page = DatasetPage(JobManager(QThreadPool()))
    qtbot.addWidget(page)

    page._on_success(
        "job-1",
        {
            "split_paths": {},
            "dataset_id": "prepared-sample",
            "counts": {"train": 80, "validation": 10, "test": 10, "invalid": 0},
            "duplicates_removed": 3,
            "manifest_path": tmp_path / "manifest.json",
        },
    )

    report = page.preview.toPlainText()
    assert "Preparation complete\nDataset: prepared-sample" in report
    assert "Train: 80 | Validation: 10 | Test: 10" in report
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
