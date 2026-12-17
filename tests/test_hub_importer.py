import json
import sys
from types import SimpleNamespace

from model_forge.datasets.hub import import_hub_dataset


def test_hub_import_streams_and_respects_record_limit(tmp_path, monkeypatch):
    calls = {}

    class FakeApi:
        def dataset_info(self, dataset_id):
            return SimpleNamespace(card_data=SimpleNamespace(license="apache-2.0"))

    def fake_load_dataset(dataset_id, **kwargs):
        calls["dataset_id"] = dataset_id
        calls.update(kwargs)
        return iter([{"text": "one"}, {"text": "two"}])

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=fake_load_dataset))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=FakeApi))

    result = import_hub_dataset("org/sample", tmp_path / "hub", "default", "train", 1)

    assert result.rows_written == 1
    assert calls == {"dataset_id": "org/sample", "name": "default", "split": "train", "streaming": True}
    assert json.loads(result.output_path.read_text(encoding="utf-8")) == {"text": "one"}
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["license"] == "apache-2.0"
    assert manifest["max_records"] == 1
    assert manifest["dataset_id"] == result.dataset_id
    assert manifest["source_dataset_id"] == "org/sample"


def test_hub_import_sanitizes_split_for_output_path(tmp_path, monkeypatch):
    class FakeApi:
        def dataset_info(self, dataset_id):
            raise RuntimeError("offline")

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(
        load_dataset=lambda *args, **kwargs: iter([{"text": "safe"}])
    ))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=FakeApi))

    result = import_hub_dataset("org/sample", tmp_path / "hub", split="../../outside", max_records=1)
    assert result.output_path.resolve().is_relative_to((tmp_path / "hub").resolve())



def test_hub_import_defaults_to_all_records_when_limit_is_zero(tmp_path, monkeypatch):
    class FakeApi:
        def dataset_info(self, dataset_id):
            return SimpleNamespace(card_data=SimpleNamespace(license="cc-by-sa-3.0"))

    records = [{"text": f"record {index}"} for index in range(2500)]
    calls = {}

    def fake_load_dataset(dataset_id, **kwargs):
        calls["kwargs"] = kwargs
        return iter(records)

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=fake_load_dataset))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=FakeApi))

    result = import_hub_dataset("Salesforce/wikitext", tmp_path / "hub", "wikitext-103-raw-v1", "train")

    assert result.rows_written == 2500
    assert calls["kwargs"]["streaming"] is True
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["rows"] == 2500
    assert manifest["max_records"] is None
