import pytest

torch = pytest.importorskip("torch")

from model_forge.models.config import ModelConfig
from model_forge.models.decoder import ForgeDecoderForCausalLM
from model_forge.training.scratch import ScratchTrainingConfig, train_scratch_model


def tiny_model():
    return ForgeDecoderForCausalLM(ModelConfig(
        vocab_size=512, hidden_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=128, max_position_embeddings=128,
    ))


def test_scratch_training_writes_metrics_and_checkpoint(tmp_path):
    tokens = torch.randint(0, 512, (256,))
    config = ScratchTrainingConfig(
        max_steps=2, batch_size=2, sequence_length=8,
        eval_interval=1, eval_batches=1, checkpoint_interval=1,
    )
    result = train_scratch_model(
        tiny_model(), tokens, tmp_path, config,
        validation_tokens=tokens.clone(), device="cpu",
    )
    assert result["status"] == "completed"
    assert result["step"] == 2
    assert result["checkpoint"].is_file()
    assert len(result["history"]) == 2
    assert "validation_loss" in result["history"][-1]
    assert result["history"][-1]["tokens_per_second"] > 0
    assert result["history"][-1]["tokens_per_second"] * result["history"][-1]["step_seconds"] == pytest.approx(2 * 7)
    assert result["history"][-1]["step_seconds"] > 0
    assert result["history"][-1]["elapsed_seconds"] >= result["history"][-1]["step_seconds"]
    assert result["history"][-1]["eta_seconds"] == 0
    assert result["history"][-1]["gradient_norm"] >= 0


def test_scratch_training_resume_continues_from_checkpoint(tmp_path):
    tokens = torch.randint(0, 512, (256,))
    first = ScratchTrainingConfig(
        max_steps=1, batch_size=2, sequence_length=8,
        eval_interval=0, checkpoint_interval=1,
    )
    initial = train_scratch_model(tiny_model(), tokens, tmp_path, first)
    second = ScratchTrainingConfig(
        max_steps=2, batch_size=2, sequence_length=8,
        eval_interval=0, checkpoint_interval=1,
    )
    resumed = train_scratch_model(
        tiny_model(), tokens, tmp_path, second, resume_from=initial["checkpoint"]
    )
    assert resumed["status"] == "completed"
    assert resumed["step"] == 2


def test_training_rejects_too_short_token_stream(tmp_path):
    config = ScratchTrainingConfig(max_steps=1, sequence_length=16)
    with pytest.raises(ValueError, match="enough tokens"):
        train_scratch_model(tiny_model(), torch.ones(8, dtype=torch.long), tmp_path, config)

def test_training_refuses_to_overwrite_existing_run(tmp_path):
    tokens = torch.randint(0, 512, (256,))
    config = ScratchTrainingConfig(
        max_steps=1, batch_size=2, sequence_length=8,
        eval_interval=0, checkpoint_interval=1,
    )
    train_scratch_model(tiny_model(), tokens, tmp_path, config)
    with pytest.raises(FileExistsError, match="Choose a new output folder"):
        train_scratch_model(tiny_model(), tokens, tmp_path, config)


def test_resume_rejects_changed_dataset_lineage(tmp_path):
    tokens = torch.randint(0, 512, (256,))
    config = ScratchTrainingConfig(
        max_steps=1, batch_size=2, sequence_length=8,
        eval_interval=0, checkpoint_interval=1,
    )
    initial = train_scratch_model(
        tiny_model(), tokens, tmp_path, config, run_metadata={"dataset_sha256": "a"}
    )
    with pytest.raises(ValueError, match="lineage"):
        train_scratch_model(
            tiny_model(), tokens, tmp_path, config,
            resume_from=initial["checkpoint"],
            run_metadata={"dataset_sha256": "b"},
        )



def test_scratch_training_supports_activation_checkpointing(tmp_path):
    tokens = torch.randint(0, 512, (256,))
    config = ScratchTrainingConfig(
        max_steps=1, batch_size=2, sequence_length=8,
        eval_interval=0, checkpoint_interval=1,
        activation_checkpointing=True,
    )
    result = train_scratch_model(tiny_model(), tokens, tmp_path, config, device="cpu")
    assert result["status"] == "completed"
    assert result["history"][0]["activation_checkpointing"] == 1
    assert result["history"][0]["precision"] == "fp32"


def test_resume_rejects_changed_training_configuration(tmp_path):
    tokens = torch.randint(0, 512, (256,))
    original = ScratchTrainingConfig(
        max_steps=1, batch_size=2, sequence_length=8,
        learning_rate=3e-4, eval_interval=0, checkpoint_interval=1,
    )
    initial = train_scratch_model(tiny_model(), tokens, tmp_path, original)
    changed = ScratchTrainingConfig(
        max_steps=2, batch_size=2, sequence_length=8,
        learning_rate=1e-4, eval_interval=0, checkpoint_interval=1,
    )
    with pytest.raises(ValueError, match="training configuration"):
        train_scratch_model(
            tiny_model(), tokens, tmp_path, changed, resume_from=initial["checkpoint"]
        )


def test_cancelled_training_can_resume_from_last_checkpoint(tmp_path):
    import threading

    tokens = torch.randint(0, 512, (256,))
    config = ScratchTrainingConfig(
        max_steps=3, batch_size=2, sequence_length=8,
        eval_interval=0, checkpoint_interval=1,
    )
    cancel = threading.Event()

    def stop_after_first_step(step, metrics):
        if step == 1:
            cancel.set()

    interrupted = train_scratch_model(
        tiny_model(), tokens, tmp_path, config,
        cancel_event=cancel, progress=stop_after_first_step,
    )
    assert interrupted["status"] == "cancelled"
    assert interrupted["step"] == 1

    resumed_config = ScratchTrainingConfig(
        max_steps=2, batch_size=2, sequence_length=8,
        eval_interval=0, checkpoint_interval=1,
    )
    resumed = train_scratch_model(
        tiny_model(), tokens, tmp_path, resumed_config,
        resume_from=interrupted["checkpoint"],
    )
    assert resumed["status"] == "completed"
    assert resumed["step"] == 2
