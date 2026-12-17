from __future__ import annotations

import hashlib
import json

import pytest

torch = pytest.importorskip("torch")
tokenizers = pytest.importorskip("tokenizers")

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from model_forge.exporting.bundle import create_checkpoint_bundle
from model_forge.inference import generate, load_forge_bundle
from model_forge.models.config import ModelConfig
from model_forge.models.decoder import ForgeDecoderForCausalLM
from model_forge.models.tokenizer import SPECIAL_TOKENS
from model_forge.training.scratch import ScratchTrainingConfig, train_scratch_model


def make_bundle(tmp_path):
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=512,
        min_frequency=1,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(["A small test corpus for native model inference."], trainer)
    tokenizer_path = tokenizer_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    tokenizer_manifest = {
        "schema_version": 1,
        "actual_vocab_size": tokenizer.get_vocab_size(),
        "tokenizer_sha256": tokenizer_hash,
    }
    (tokenizer_dir / "manifest.json").write_text(
        json.dumps(tokenizer_manifest), encoding="utf-8"
    )

    config = ModelConfig(
        vocab_size=tokenizer.get_vocab_size(),
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        max_position_embeddings=128,
        tokenizer_sha256=tokenizer_hash,
    )
    config_path = tmp_path / "config.json"
    config.save(config_path)

    model = ForgeDecoderForCausalLM(config)
    run_dir = tmp_path / "run"
    tokens = torch.randint(0, config.vocab_size, (256,), dtype=torch.long)
    training = ScratchTrainingConfig(
        max_steps=1,
        batch_size=2,
        sequence_length=8,
        eval_interval=0,
        checkpoint_interval=1,
    )
    trained = train_scratch_model(model, tokens, run_dir, training, device="cpu")
    bundle = create_checkpoint_bundle(
        trained["checkpoint"],
        config_path,
        tokenizer_dir,
        tmp_path / "bundles",
        model_name="Test Forge",
    )
    return bundle["bundle_path"]


def test_native_bundle_loads_and_generates_on_cpu(tmp_path):
    bundle = make_bundle(tmp_path)
    loaded = load_forge_bundle(bundle, device="cpu")
    assert loaded["checkpoint_step"] == 1
    assert loaded["config"].vocab_size == loaded["tokenizer"].get_vocab_size()
    result = generate(
        loaded,
        "A small test",
        max_new_tokens=3,
        temperature=0,
    )
    assert result["status"] == "completed"
    assert 1 <= result["generated_tokens"] <= 3
    assert isinstance(result["text"], str)


def test_native_bundle_rejects_tampered_checkpoint(tmp_path):
    bundle = make_bundle(tmp_path)
    checkpoint = tmp_path / "bundles" / "Test-Forge-forge-checkpoint" / "checkpoint.pt"
    checkpoint.write_bytes(checkpoint.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="size mismatch|SHA-256"):
        load_forge_bundle(bundle)


def test_generation_validates_sampling_settings(tmp_path):
    bundle = make_bundle(tmp_path)
    loaded = load_forge_bundle(bundle)
    with pytest.raises(ValueError, match="top_p"):
        generate(loaded, "hello", max_new_tokens=1, top_p=0)
    with pytest.raises(ValueError, match="Prompt"):
        generate(loaded, "   ", max_new_tokens=1)


def test_generation_can_be_cancelled(tmp_path):
    import threading

    bundle = make_bundle(tmp_path)
    loaded = load_forge_bundle(bundle)
    cancel = threading.Event()
    cancel.set()
    result = generate(loaded, "hello", max_new_tokens=5, cancel_event=cancel)
    assert result["status"] == "cancelled"
    assert result["generated_tokens"] == 0
