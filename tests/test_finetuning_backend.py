import json

from model_forge.finetuning.backend import (
    _load_dataset,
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


def test_conversation_dataset_rejects_tool_calls_without_tool_schemas():
    dataset = FakeDataset([{
        "messages": [
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call-1",
                "type": "function",
                "function": {"name": "weather", "arguments": {}},
            }]},
        ],
        "metadata": {},
    }])

    try:
        validate_conversation_dataset(dataset, "Training")
    except ValueError as exc:
        assert "no tools schema column" in str(exc)
    else:
        raise AssertionError("Expected tool-call data without schemas to be rejected.")


def test_conversation_dataset_preserves_valid_tool_call_sequences():
    tools = [{
        "type": "function",
        "function": {
            "name": "weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }]
    calls = [{
        "id": "call-1",
        "type": "function",
        "function": {"name": "weather", "arguments": {"city": "London"}},
    }]
    dataset = FakeDataset([{
        "messages": [
            {"role": "user", "content": "Weather in London?"},
            {"role": "assistant", "content": None, "tool_calls": calls},
            {"role": "tool", "tool_call_id": "call-1", "name": "weather", "content": "Rain"},
            {"role": "assistant", "content": "It is raining."},
        ],
        "tools": tools,
        "metadata": {"source": "unit"},
    }], ["messages", "tools", "metadata"])

    cleaned = validate_conversation_dataset(dataset, "Training")

    assert cleaned.column_names == ["messages", "tools"]
    assert cleaned[0]["messages"][1]["tool_calls"] == calls
    assert cleaned[0]["tools"] == tools


def test_conversation_dataset_rejects_unmatched_tool_response():
    dataset = FakeDataset([{
        "messages": [
            {"role": "tool", "tool_call_id": "missing", "content": "result"},
            {"role": "assistant", "content": "Done."},
        ],
        "tools": [],
    }], ["messages", "tools"])
    try:
        validate_conversation_dataset(dataset, "Training")
    except ValueError as exc:
        assert "without a matching call" in str(exc)
    else:
        raise AssertionError("Expected an orphan tool response to be rejected.")



def test_run_sft_end_to_end_with_fake_optional_backend_modules(tmp_path):
    import json
    from pathlib import Path
    from types import SimpleNamespace

    from model_forge.finetuning.backend import run_sft

    class Dataset(FakeDataset):
        pass

    class Tokenizer:
        chat_template = "{% generation %}{{ message }}{% endgeneration %}"
        pad_token = "pad"
        eos_token = "eos"

        def save_pretrained(self, directory):
            target = Path(directory)
            target.mkdir(parents=True, exist_ok=True)
            (target / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    class TrainerCallback:
        pass

    class SFTConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class Trainer:
        last_kwargs = None

        def __init__(self, **kwargs):
            self.last_kwargs = kwargs
            Trainer.last_kwargs = kwargs
            self.state = SimpleNamespace(global_step=2, log_history=[{"loss": 0.25}])

        def train(self):
            return SimpleNamespace(metrics={"train_loss": 0.25})

        def save_model(self, directory):
            target = Path(directory)
            target.mkdir(parents=True, exist_ok=True)
            (target / "adapter_config.json").write_text("{}", encoding="utf-8")
            (target / "adapter_model.safetensors").write_bytes(b"adapter-weights")

        def save_state(self):
            return None

    class Cuda:
        def is_available(self):
            return True

        def device_count(self):
            return 1

        def set_device(self, index):
            self.selected_device = index

        def get_device_capability(self, index):
            return (7, 5)

        def get_device_properties(self, index):
            return SimpleNamespace(name="Fake GTX 1660", total_memory=6 * 1024**3)

        def mem_get_info(self, index):
            return (5 * 1024**3, 6 * 1024**3)

        def empty_cache(self):
            return None

    torch = SimpleNamespace(
        __version__="2.14.1+cu126",
        version=SimpleNamespace(cuda="12.6"),
        cuda=Cuda(),
        float16="float16",
        float32="float32",
        bfloat16="bfloat16",
        device=lambda value: SimpleNamespace(type="cuda", index=0),
    )
    tokenizer = Tokenizer()
    model = SimpleNamespace(config=SimpleNamespace(use_cache=True))
    model_load = {}
    def load_model(*args, **kwargs):
        model_load.update(kwargs)
        return model

    transformers = SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=load_model),
        AutoConfig=SimpleNamespace(
            from_pretrained=lambda *args, **kwargs: SimpleNamespace(
                is_encoder_decoder=False,
                max_position_embeddings=1024,
                model_type="gpt2",
            )
        ),
        AutoTokenizer=SimpleNamespace(
            from_pretrained=lambda *args, **kwargs: tokenizer
        ),
        TrainerCallback=TrainerCallback,
    )
    datasets = SimpleNamespace(
        load_dataset=lambda *args, **kwargs: Dataset([{
            "messages": [
                {"role": "user", "content": "Question"},
                {"role": "assistant", "content": "Answer"},
            ],
        }], ["messages"])
    )
    peft = SimpleNamespace(
        LoraConfig=lambda **kwargs: SimpleNamespace(**kwargs)
    )
    trl = SimpleNamespace(SFTConfig=SFTConfig, SFTTrainer=Trainer)
    modules = {
        "torch": torch,
        "transformers": transformers,
        "datasets": datasets,
        "peft": peft,
        "trl": trl,
    }

    base = tmp_path / "base-model"
    base.mkdir()
    (base / "config.json").write_text('{"model_type":"gpt2"}', encoding="utf-8")
    (base / "tokenizer.json").write_text("{}", encoding="utf-8")
    (base / "model.safetensors").write_bytes(b"base-weights")
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    record = json.dumps({
        "messages": [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"},
        ]
    }) + "\n"
    train.write_text(record, encoding="utf-8")
    validation.write_text(record, encoding="utf-8")
    config = FineTuningConfig(
        base_model=str(base),
        train_dataset=train,
        validation_dataset=validation,
        output_dir=tmp_path / "sft-run",
        precision="fp16",
    )
    progress = []

    result = run_sft(
        config,
        None,
        lambda percent, message: progress.append((percent, message)),
        modules_override=modules,
    )

    manifest = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert Trainer.last_kwargs["args"].kwargs["max_length"] == config.max_seq_length
    assert Path(result["adapter_dir"]).is_dir()
    assert (Path(result["adapter_dir"]) / "adapter_model.safetensors").is_file()
    assert manifest["status"] == "completed"
    assert manifest["base_model"]["fingerprint"]["fingerprint_sha256"]
    assert manifest["datasets"]["train"]["sha256"]
    assert manifest["datasets"]["validation"]["sha256"]
    assert model_load["device_map"] == {"": "cuda:0"}
    assert Trainer.last_kwargs["model"] is model
    assert model.config.use_cache is False
    assert progress[-1][0] == 100
    assert (base / "model.safetensors").read_bytes() == b"base-weights"



def test_qlora_fp16_uses_bitsandbytes_cc6_gate_not_full_lora_gate(tmp_path):
    from types import SimpleNamespace

    from model_forge.finetuning.backend import _selected_device

    class Cuda:
        def is_available(self):
            return True

        def device_count(self):
            return 1

        def set_device(self, index):
            self.selected = index

        def get_device_capability(self, index):
            return (6, 1)

    torch = SimpleNamespace(
        cuda=Cuda(),
        device=lambda value: SimpleNamespace(type="cuda", index=0),
    )
    from dataclasses import replace

    config = replace(_config(tmp_path), method="qlora", precision="fp16")

    capability, device = _selected_device(config, torch)

    assert capability == (6, 1)
    assert device.type == "cuda"


def test_full_lora_fp16_still_requires_compute_capability_seven(tmp_path):
    from types import SimpleNamespace

    from model_forge.finetuning.backend import _selected_device

    class Cuda:
        def is_available(self):
            return True

        def device_count(self):
            return 1

        def set_device(self, index):
            self.selected = index

        def get_device_capability(self, index):
            return (6, 1)

    torch = SimpleNamespace(
        cuda=Cuda(),
        device=lambda value: SimpleNamespace(type="cuda", index=0),
    )
    from dataclasses import replace

    config = replace(_config(tmp_path), precision="fp16")

    try:
        _selected_device(config, torch)
    except ValueError as exc:
        assert "compute capability 7.0" in str(exc)
    else:
        raise AssertionError("Expected full LoRA FP16 to reject CC 6.1.")



def test_memory_estimator_accounts_for_qlora_and_checkpointing():
    from types import SimpleNamespace

    from model_forge.finetuning.memory import estimate_finetuning_memory

    model_config = SimpleNamespace(
        hidden_size=2048,
        num_hidden_layers=24,
        intermediate_size=5632,
        num_attention_heads=16,
        num_key_value_heads=8,
        vocab_size=32000,
        tie_word_embeddings=True,
        hidden_act="silu",
        model_type="qwen2",
    )
    full = estimate_finetuning_memory(
        model_config,
        method="lora",
        precision="fp16",
        batch_size=1,
        sequence_length=512,
        gradient_checkpointing=True,
        lora_rank=8,
        free_vram_mib=5500,
        total_vram_mib=6144,
    )
    quantized = estimate_finetuning_memory(
        model_config,
        method="qlora",
        precision="fp16",
        batch_size=1,
        sequence_length=512,
        gradient_checkpointing=True,
        lora_rank=8,
        free_vram_mib=5500,
        total_vram_mib=6144,
    )
    assert full.parameter_count > 0
    assert quantized.base_weights_mib < full.base_weights_mib
    assert full.activation_estimate_mib == quantized.activation_estimate_mib
    assert full.reserve_mib == 614
    assert full.estimated_peak_mib > full.base_weights_mib


def test_memory_estimator_does_not_claim_unknown_architecture_fits():
    from types import SimpleNamespace

    from model_forge.finetuning.memory import estimate_finetuning_memory

    estimate = estimate_finetuning_memory(
        SimpleNamespace(model_type="custom"),
        method="lora",
        precision="fp16",
        batch_size=1,
        sequence_length=512,
        gradient_checkpointing=True,
        lora_rank=8,
        free_vram_mib=5000,
        total_vram_mib=6144,
    )
    assert estimate.parameter_count is None
    assert estimate.base_weights_fit is None
    assert estimate.estimated_peak_fit is None


def test_dataset_loader_uses_json_features_for_unstructured_tool_data(tmp_path):
    from types import SimpleNamespace

    class JsonFeature:
        pass

    class ListFeature:
        def __init__(self, feature):
            self.feature = feature

    class Features(dict):
        pass

    tools = [{
        "type": "function",
        "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}},
    }]
    dataset = FakeDataset([{
        "messages": [{"role": "assistant", "content": "Ready."}],
        "tools": tools,
    }], ["messages", "tools"])
    captured = {}

    def load_dataset(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return dataset

    datasets_module = SimpleNamespace(
        Json=JsonFeature, List=ListFeature, Features=Features
    )
    source = tmp_path / "train.jsonl"
    source.write_text(json.dumps({"messages": [{"role": "assistant", "content": "Ready."}], "tools": tools}) + "\n", encoding="utf-8")
    cleaned = _load_dataset(
        load_dataset,
        source,
        "Training",
        datasets_module=datasets_module,
    )

    assert isinstance(captured["kwargs"]["features"], Features)
    assert isinstance(captured["kwargs"]["features"]["messages"], ListFeature)
    assert isinstance(captured["kwargs"]["features"]["messages"].feature, JsonFeature)
    assert isinstance(captured["kwargs"]["features"]["tools"], ListFeature)
    assert isinstance(captured["kwargs"]["features"]["tools"].feature, JsonFeature)
    assert cleaned.column_names == ["messages", "tools"]
