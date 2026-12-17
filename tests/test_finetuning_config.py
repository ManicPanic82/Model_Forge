from pathlib import Path

from model_forge.finetuning.config import FineTuningConfig


def _make_config(tmp_path, **overrides):
    base = tmp_path / "base-model"
    base.mkdir(exist_ok=True)
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    train.write_text('{"messages":[{"role":"assistant","content":"hi"}]}\n', encoding="utf-8")
    validation.write_text('{"messages":[{"role":"assistant","content":"hello"}]}\n', encoding="utf-8")
    values = {
        "base_model": str(base),
        "train_dataset": train,
        "validation_dataset": validation,
        "output_dir": tmp_path / "fine-tuned-output",
    }
    values.update(overrides)
    return FineTuningConfig(**values)


def test_finetuning_config_validates_and_round_trips_atomically(tmp_path):
    config = _make_config(tmp_path)
    assert config.validate() == []

    destination = config.save(tmp_path / "configs" / "sft.json")
    loaded = FineTuningConfig.load(destination)

    assert loaded == config
    assert destination.is_file()
    assert not destination.with_suffix(".json.tmp").exists()


def test_hub_base_requires_immutable_revision(tmp_path):
    config = _make_config(tmp_path, base_model="Qwen/Qwen3-0.6B")
    errors = config.validate()

    assert any("immutable 40-character commit revision" in error for error in errors)

    pinned = _make_config(
        tmp_path,
        base_model="Qwen/Qwen3-0.6B",
        revision="a" * 40,
    )
    assert pinned.validate() == []


def test_qlora_rejects_fp32_compute_and_train_validation_alias(tmp_path):
    config = _make_config(
        tmp_path,
        method="qlora",
        precision="fp32",
        validation_dataset=tmp_path / "train.jsonl",
    )
    errors = config.validate()

    assert any("QLoRA requires FP16 or BF16" in error for error in errors)
    assert any("different files" in error for error in errors)


def test_finetuning_config_rejects_output_inside_base_model(tmp_path):
    base = tmp_path / "base-model"
    base.mkdir()
    train = tmp_path / "train.jsonl"
    train.write_text('{"messages":[{"role":"assistant","content":"hi"}]}\n', encoding="utf-8")
    config = FineTuningConfig(
        base_model=str(base),
        train_dataset=train,
        output_dir=base / "adapter-output",
    )

    assert any("must not be inside the base-model directory" in error for error in config.validate())



def test_dataset_manifest_prevents_using_test_split_for_sft(tmp_path):
    base = tmp_path / "base-model"
    base.mkdir(exist_ok=True)
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    test = tmp_path / "test.jsonl"
    for path in (train, validation, test):
        path.write_text('{"messages":[{"role":"assistant","content":"sample"}]}\n', encoding="utf-8")
    manifest = tmp_path / "dataset-manifest.json"
    manifest.write_text(
        __import__("json").dumps({
            "splits": {
                "train": {"path": "train.jsonl"},
                "validation": {"path": "validation.jsonl"},
                "test": {"path": "test.jsonl"},
            }
        }),
        encoding="utf-8",
    )
    config = FineTuningConfig(
        base_model=str(base),
        train_dataset=train,
        validation_dataset=test,
        dataset_manifest_path=manifest,
        output_dir=tmp_path / "run",
    )

    errors = config.validate()

    assert any("test split is reserved" in error.lower() for error in errors)



def test_finetuning_config_rejects_current_directory_as_output(tmp_path, monkeypatch):
    config = _make_config(tmp_path, output_dir=Path("."))
    assert any(
        "dedicated fine-tuning output directory" in error
        for error in config.validate()
    )
