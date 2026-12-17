"""Small, readable decoder-only Transformer used by the scratch-training track.

PyTorch is an optional dependency. Install the `training` extra before importing
this module. The implementation favours correctness and inspectability over
kernel-level performance; specialised backends can replace it later.
"""
from __future__ import annotations

import math
from typing import NamedTuple

try:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F
    from torch.utils.checkpoint import checkpoint
except ImportError as exc:  # pragma: no cover - depends on optional installation
    raise ImportError(
        "The Forge decoder requires PyTorch. Install Model Forge with the "
        'training extra: python -m pip install -e ".[training]".'
    ) from exc

from model_forge.models.config import ModelConfig


class CausalLMOutput(NamedTuple):
    logits: Tensor
    loss: Tensor | None


class RMSNorm(nn.Module):
    """RMSNorm with variance accumulation in float32 for numerical stability."""

    def __init__(self, width: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, hidden: Tensor) -> Tensor:
        input_dtype = hidden.dtype
        variance = hidden.float().pow(2).mean(dim=-1, keepdim=True)
        normalised = hidden.float() * torch.rsqrt(variance + self.eps)
        return (normalised.to(input_dtype) * self.weight.to(input_dtype))


def _rotate_half(value: Tensor) -> Tensor:
    first, second = value.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _build_rope_cache(
    time_steps: int, head_dim: int, theta: float, device: torch.device, dtype: torch.dtype
) -> tuple[Tensor, Tensor]:
    """Build rotary tables once per model forward, shared by every decoder block."""
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(time_steps, device=device, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    embedding = torch.cat((angles, angles), dim=-1)
    cos = embedding.cos().to(dtype)[None, None, :, :]
    sin = embedding.sin().to(dtype)[None, None, :, :]
    return cos, sin


def _apply_rope(
    query: Tensor, key: Tensor, cos: Tensor, sin: Tensor
) -> tuple[Tensor, Tensor]:
    """Apply precomputed rotary tables to [batch, heads, time, dim] tensors."""
    return (
        query * cos + _rotate_half(query) * sin,
        key * cos + _rotate_half(key) * sin,
    )


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rope_theta = config.rope_theta
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(self, hidden: Tensor, rope_cos: Tensor, rope_sin: Tensor) -> Tensor:
        batch, sequence, _ = hidden.shape
        query = self.q_proj(hidden).view(
            batch, sequence, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key = self.k_proj(hidden).view(
            batch, sequence, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)
        value = self.v_proj(hidden).view(
            batch, sequence, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)
        query, key = _apply_rope(query, key, rope_cos, rope_sin)

        # Expand KV heads for broad PyTorch-version compatibility. This is
        # mathematically equivalent to native GQA, though not as memory efficient.
        if self.num_kv_heads != self.num_heads:
            repeats = self.num_heads // self.num_kv_heads
            key = key.repeat_interleave(repeats, dim=1)
            value = value.repeat_interleave(repeats, dim=1)

        attended = F.scaled_dot_product_attention(
            query, key, value, attn_mask=None, dropout_p=0.0, is_causal=True
        )
        attended = attended.transpose(1, 2).contiguous().view(
            batch, sequence, self.num_heads * self.head_dim
        )
        return self.o_proj(attended)


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


class DecoderBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = GroupedQueryAttention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = SwiGLU(config)

    def forward(self, hidden: Tensor, rope_cos: Tensor, rope_sin: Tensor) -> Tensor:
        hidden = hidden + self.self_attn(self.input_layernorm(hidden), rope_cos, rope_sin)
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class ForgeDecoderForCausalLM(nn.Module):
    """Forge decoder v1: RMSNorm, RoPE, GQA, SwiGLU and next-token loss."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        errors = config.validate()
        if errors:
            raise ValueError("Invalid model configuration: " + "; ".join(errors))
        self.config = config
        self.gradient_checkpointing = False
        dtype = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[config.dtype]
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [DecoderBlock(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        if config.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.apply(self._initialise)
        if self.lm_head is not None:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        residual_scale = 0.02 / math.sqrt(2 * config.num_hidden_layers)
        for layer in self.layers:
            nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=residual_scale)
            nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=residual_scale)
        self.to(dtype=dtype)

    def gradient_checkpointing_enable(self) -> None:
        """Recompute decoder blocks during backward to trade compute for memory."""
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing = False

    @staticmethod
    def _initialise(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: Tensor, labels: Tensor | None = None) -> CausalLMOutput:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence].")
        if input_ids.shape[1] < 1:
            raise ValueError("Input sequence must contain at least one token.")
        if input_ids.shape[1] > self.config.max_position_embeddings:
            raise ValueError(
                f"Sequence length {input_ids.shape[1]} exceeds configured context "
                f"{self.config.max_position_embeddings}."
            )
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must contain integer token IDs.")
        if input_ids.numel() and (
            int(input_ids.min()) < 0 or int(input_ids.max()) >= self.config.vocab_size
        ):
            raise ValueError("input_ids contains a token outside the configured vocabulary.")
        if labels is not None and labels.shape != input_ids.shape:
            raise ValueError("labels must have the same [batch, sequence] shape as input_ids.")
        if labels is not None and input_ids.shape[1] < 2:
            raise ValueError("At least two tokens are required to calculate next-token loss.")

        hidden = self.embed_tokens(input_ids)
        rope_cos, rope_sin = _build_rope_cache(
            input_ids.shape[1], self.config.head_dim, self.config.rope_theta,
            hidden.device, hidden.dtype,
        )
        for layer in self.layers:
            if self.training and self.gradient_checkpointing and torch.is_grad_enabled():
                hidden = checkpoint(layer, hidden, rope_cos, rope_sin, use_reentrant=False)
            else:
                hidden = layer(hidden, rope_cos, rope_sin)
        hidden = self.norm(hidden)
        logits = F.linear(
            hidden,
            self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight,
        ).float()
        loss = None
        if labels is not None:
            # Shift labels one position left: each position predicts the next
            # token, never the token whose embedding it has just consumed.
            shifted_logits = logits[:, :-1, :].contiguous()
            shifted_labels = labels[:, 1:].to(device=logits.device, dtype=torch.long).contiguous()
            loss = F.cross_entropy(
                shifted_logits.reshape(-1, self.config.vocab_size),
                shifted_labels.reshape(-1),
                ignore_index=-100,
            )
        return CausalLMOutput(logits=logits, loss=loss)
