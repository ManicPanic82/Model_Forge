import pytest

torch = pytest.importorskip("torch")

from model_forge.models.config import ModelConfig
from model_forge.models.decoder import ForgeDecoderForCausalLM, RMSNorm


def tiny_config(**overrides):
    values = dict(
        vocab_size=512,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        max_position_embeddings=128,
    )
    values.update(overrides)
    return ModelConfig(**values)


def test_decoder_forward_logits_and_next_token_loss():
    model = ForgeDecoderForCausalLM(tiny_config())
    tokens = torch.randint(0, 512, (2, 16))
    result = model(tokens, labels=tokens)
    assert result.logits.shape == (2, 16, 512)
    assert result.loss is not None
    assert torch.isfinite(result.loss)


def test_loss_is_calculated_from_next_token_shift():
    model = ForgeDecoderForCausalLM(tiny_config())
    tokens = torch.randint(0, 512, (2, 8))
    result = model(tokens, labels=tokens)
    expected = torch.nn.functional.cross_entropy(
        result.logits[:, :-1, :].reshape(-1, 512),
        tokens[:, 1:].reshape(-1),
    )
    assert torch.allclose(result.loss, expected)


def test_single_token_input_is_valid_for_inference_but_not_training():
    model = ForgeDecoderForCausalLM(tiny_config())
    token = torch.randint(0, 512, (1, 1))
    assert model(token).logits.shape == (1, 1, 512)
    with pytest.raises(ValueError, match="At least two tokens"):
        model(token, labels=token)


def test_decoder_backward_updates_parameters():
    model = ForgeDecoderForCausalLM(tiny_config())
    tokens = torch.randint(0, 512, (2, 12))
    before = model.embed_tokens.weight.detach().clone()
    result = model(tokens, labels=tokens)
    result.loss.backward()
    assert model.embed_tokens.weight.grad is not None
    assert torch.isfinite(model.embed_tokens.weight.grad).all()
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimiser.step()
    assert not torch.equal(before, model.embed_tokens.weight.detach())


def test_decoder_supports_single_kv_head_and_tied_embeddings():
    model = ForgeDecoderForCausalLM(tiny_config(num_key_value_heads=1))
    assert model.lm_head is None
    tokens = torch.randint(0, 512, (1, 1))
    assert model(tokens).logits.shape == (1, 1, 512)


def test_decoder_rejects_context_overflow_and_bad_shapes():
    model = ForgeDecoderForCausalLM(tiny_config(max_position_embeddings=128))
    with pytest.raises(ValueError, match="exceeds configured context"):
        model(torch.ones((1, 129), dtype=torch.long))
    with pytest.raises(ValueError, match="same"):
        model(torch.ones((1, 4), dtype=torch.long), labels=torch.ones((1, 3), dtype=torch.long))


def test_decoder_rejects_invalid_configuration_before_allocation():
    with pytest.raises(ValueError, match="Invalid model configuration"):
        ForgeDecoderForCausalLM(tiny_config(num_attention_heads=3))


def test_rmsnorm_preserves_input_shape_and_dtype():
    norm = RMSNorm(64)
    values = torch.randn(2, 5, 64)
    result = norm(values)
    assert result.shape == values.shape
    assert result.dtype == values.dtype



def test_activation_checkpointing_preserves_backward_gradients():
    model = ForgeDecoderForCausalLM(tiny_config())
    model.gradient_checkpointing_enable()
    model.train()
    tokens = torch.randint(0, 512, (2, 12))
    result = model(tokens, labels=tokens)
    result.loss.backward()
    assert model.gradient_checkpointing
    assert model.embed_tokens.weight.grad is not None
    assert torch.isfinite(model.embed_tokens.weight.grad).all()


def test_activation_checkpointing_can_be_disabled():
    model = ForgeDecoderForCausalLM(tiny_config())
    model.gradient_checkpointing_enable()
    model.gradient_checkpointing_disable()
    assert not model.gradient_checkpointing


def test_rope_tables_are_shared_and_have_expected_shape():
    from model_forge.models.decoder import _build_rope_cache

    cos, sin = _build_rope_cache(12, 16, 10000.0, torch.device("cpu"), torch.float32)
    assert cos.shape == (1, 1, 12, 16)
    assert sin.shape == (1, 1, 12, 16)
    assert torch.allclose(cos[..., 0, :], torch.ones_like(cos[..., 0, :]))
    assert torch.allclose(sin[..., 0, :], torch.zeros_like(sin[..., 0, :]))
