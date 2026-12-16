import pytest

torch = pytest.importorskip("torch")

from model_forge.models.config import ModelConfig
from model_forge.training.preflight import run_scratch_preflight
from model_forge.training.scratch import ScratchTrainingConfig


def test_cpu_preflight_runs_disposable_training_step():
    config = ModelConfig(
        vocab_size=512, hidden_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=128, max_position_embeddings=128,
    )
    training = ScratchTrainingConfig(
        max_steps=1, batch_size=1, sequence_length=8,
        eval_interval=0, checkpoint_interval=0,
    )
    result = run_scratch_preflight(config, training, "cpu")
    assert result["passed"] is True
    assert result["evidence"] == "preflight_verified"
    assert result["sequence_length"] == 8
