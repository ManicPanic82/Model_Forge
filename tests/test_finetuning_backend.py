from model_forge.finetuning.backend import (
    build_sft_training_args,
    validate_conversation_dataset,
)
from model_forge.finetuning.config import FineTuningConfig


class FakeDataset:
    def __init__(self, rows, columns=None):
        self.rows = rows
        self.column_names = columns or ["messages", "metadata"]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]

    def remove_columns(self, columns):
        kept = [name for name in self.column_names if name not in columns]
        rows = [{key: row[key] for key in kept} for row in self.rows]
        return FakeDataset(rows, kept)


def _config(tmp_path, validation=True):
    base = tmp_path / "base-model"
    base.mkdir(exist_ok=True)
    train = tmp_path / "train.jsonl"
    train.write_text('{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]}\n', encoding="utf-8")
    validation_path = None
    if validation:
        validation_path = tmp_path / "validation.jsonl"
        validation_path.write_text('{"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"b"}]}\n', encoding="utf-8")
    return FineTuningConfig(
        base_model=str(base),
        train_dataset=train,
        validation_dataset=validation_path,
        output_dir=tmp_path / "run",
    )


def test_sft_training_args_use_validation_and_selected_precision(tmp_path):
    class CaptureConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    config = _config(tmp_path)
    args = build_sft_training_args(
        config,
        CaptureConfig,
        has_validation=True,
        model_init_kwargs={"dtype": "float16", "device_map": {"": "cuda:0"}},
    )

    assert args.kwargs["eval_strategy"] == "steps"
    assert args.kwargs["max_length"] == config.max_seq_length
    assert args.kwargs["fp16"] is True
    assert args.kwargs["bf16"] is False
    assert args.kwargs["model_init_kwargs"]["device_map"] == {"": "cuda:0"}


def test_sft_training_args_disable_evaluation_without_validation(tmp_path):
    class CaptureConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    config = _config(tmp_path, validation=False)
    args = build_sft_training_args(config, CaptureConfig, has_validation=False)

    assert args.kwargs["eval_strategy"] == "no"
    assert args.kwargs["gradient_checkpointing"] is True
    assert args.kwargs["seed"] == 42


def test_conversation_dataset_discards_metadata_and_keeps_messages():
    dataset = FakeDataset([{
        "messages": [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
        ],
        "metadata": {"source": "test"},
    }])

    cleaned = validate_conversation_dataset(dataset, "Training")

    assert cleaned.column_names == ["messages"]
    assert cleaned[0]["messages"][1]["content"] == "answer"


def test_conversation_dataset_rejects_tool_calls_until_tool_training_phase():
    dataset = FakeDataset([{
        "messages": [
            {"role": "assistant", "content": None, "tool_calls": [{"id": "call-1"}]},
        ],
        "metadata": {},
    }])

    try:
        validate_conversation_dataset(dataset, "Training")
    except ValueError as exc:
        assert "Phase 7" in str(exc)
    else:
        raise AssertionError("Expected tool-call dataset to be rejected.")
