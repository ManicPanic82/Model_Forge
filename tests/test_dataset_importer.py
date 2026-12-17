import json

import pytest

from model_forge.datasets.importer import DatasetImportError, import_dataset, inspect_dataset


def test_jsonl_preview_and_import_preserve_records(tmp_path):
    source = tmp_path / "training.jsonl"
    source.write_text('{"text":"hello"}\n{"text":"world"}\n', encoding="utf-8")
    preview = inspect_dataset(source)
    assert preview.total_rows is None
    assert preview.columns == ("text",)

    result = import_dataset(source, tmp_path / "datasets")
    assert result.rows_written == 2
    records = [json.loads(line) for line in result.output_path.read_text(encoding="utf-8").splitlines()]
    assert records == [{"text": "hello"}, {"text": "world"}]
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["sha256"] == result.sha256
    assert manifest["license"] is None


def test_csv_import(tmp_path):
    source = tmp_path / "data.csv"
    source.write_text("prompt,response\nhi,hello\n", encoding="utf-8")
    preview = inspect_dataset(source)
    assert preview.total_rows == 1
    result = import_dataset(source, tmp_path / "datasets")
    assert result.rows_written == 1


def test_empty_dataset_is_rejected_and_cleaned(tmp_path):
    source = tmp_path / "empty.jsonl"
    source.write_text("\n", encoding="utf-8")
    with pytest.raises(DatasetImportError):
        import_dataset(source, tmp_path / "datasets")
    assert list((tmp_path / "datasets").iterdir()) == []


def test_invalid_jsonl_reports_line_number(tmp_path):
    source = tmp_path / "broken.jsonl"
    source.write_text('{"ok": true}\nnot-json\n', encoding="utf-8")
    with pytest.raises(DatasetImportError, match="line 2"):
        inspect_dataset(source)


def test_import_rejects_directory_with_actionable_message(tmp_path):
    folder = tmp_path / "dataset-folder"
    folder.mkdir()
    with pytest.raises(DatasetImportError, match="folder was selected instead of a dataset file"):
        import_dataset(folder, tmp_path / "imports")


def test_parquet_import_uses_datasets_loader(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    calls = {}

    def fake_load_dataset(builder, **kwargs):
        calls["builder"] = builder
        calls.update(kwargs)
        return iter([{"text": "parquet row"}])

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=fake_load_dataset))
    source = tmp_path / "sample.parquet"
    source.write_bytes(b"fake parquet payload")
    result = import_dataset(source, tmp_path / "imports")

    assert calls == {
        "builder": "parquet",
        "data_files": {"train": str(source.resolve())},
        "split": "train",
        "streaming": True,
    }
    assert result.rows_written == 1
    assert json.loads(result.output_path.read_text(encoding="utf-8")) == {"text": "parquet row"}


@pytest.mark.parametrize(
    "payload, expected",
    [
        ('[{"text":"one"},{"text":"two"},{"text":"three"}]', 3),
        ('{"data":[{"text":"one"},{"text":"two"}],"metadata":{"source":"test"}}', 2),
        ('{"records":[{"text":"one"}]}', 1),
        ('{"text":"single record"}', 1),
        ("[]", 0),
    ],
)
def test_json_import_streams_supported_shapes(tmp_path, monkeypatch, payload, expected):
    import model_forge.datasets.importer as importer

    source = tmp_path / "records.json"
    source.write_text(payload, encoding="utf-8")

    def reject_full_load(*args, **kwargs):
        raise AssertionError("json.load must not be used for streaming JSON import")

    monkeypatch.setattr(importer.json, "load", reject_full_load)
    preview = inspect_dataset(source, sample_size=2)
    assert preview.total_rows == expected
    assert preview.rows_sampled == min(expected, 2)

    if expected:
        result = import_dataset(source, tmp_path / "imports")
        assert result.rows_written == expected
