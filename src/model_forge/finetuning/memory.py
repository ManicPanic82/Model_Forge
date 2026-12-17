"""Conservative, explicitly approximate fine-tuning VRAM estimates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class FineTuningMemoryEstimate:
    """A lower-bound weight estimate plus a rough training-memory allowance."""

    parameter_count: int | None
    base_weights_mib: int | None
    adapter_optimizer_mib: int | None
    activation_estimate_mib: int | None
    estimated_peak_mib: int | None
    free_vram_mib: int | None
    reserve_mib: int | None
    available_after_reserve_mib: int | None
    base_weights_fit: bool | None
    estimated_peak_fit: bool | None
    method: str
    precision: str
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_decoder_parameters(model_config: Any) -> int | None:
    """Estimate common decoder-only Transformer parameter counts from config fields."""
    hidden = getattr(model_config, "hidden_size", None) or getattr(model_config, "n_embd", None)
    layers = getattr(model_config, "num_hidden_layers", None) or getattr(model_config, "n_layer", None)
    intermediate = (
        getattr(model_config, "intermediate_size", None)
        or getattr(model_config, "n_inner", None)
    )
    vocab = getattr(model_config, "vocab_size", None)
    heads = getattr(model_config, "num_attention_heads", None) or getattr(model_config, "n_head", None)
    kv_heads = getattr(model_config, "num_key_value_heads", None) or heads
    if not all(isinstance(value, int) and value > 0 for value in (hidden, layers, vocab)):
        return None
    if intermediate is None:
        intermediate = 4 * hidden
    if not isinstance(intermediate, int) or intermediate <= 0:
        return None

    if isinstance(heads, int) and heads > 0 and isinstance(kv_heads, int) and kv_heads > 0:
        head_dim = getattr(model_config, "head_dim", None) or hidden // heads
        attention = hidden * (hidden + 2 * kv_heads * head_dim) + hidden * hidden
    else:
        attention = 4 * hidden * hidden

    activation = str(getattr(model_config, "hidden_act", "silu")).lower()
    gated_mlp = activation in {"silu", "swish", "gelu_pytorch_tanh"} or "swiglu" in activation
    mlp = (3 if gated_mlp else 2) * hidden * intermediate
    norms = 4 * hidden
    tied = bool(getattr(model_config, "tie_word_embeddings", False))
    embeddings = vocab * hidden * (1 if tied else 2)

    model_type = str(getattr(model_config, "model_type", "")).lower()
    position_embeddings = (
        int(getattr(model_config, "n_positions", 0) or 0) * hidden
        if model_type in {"gpt2", "gpt_neo", "gptj"}
        else 0
    )
    return int(embeddings + position_embeddings + layers * (attention + mlp + norms))


def estimate_finetuning_memory(
    model_config: Any,
    *,
    method: str,
    precision: str,
    batch_size: int,
    sequence_length: int,
    gradient_checkpointing: bool,
    lora_rank: int,
    free_vram_mib: int | None,
    total_vram_mib: int | None,
) -> FineTuningMemoryEstimate:
    """Estimate memory without allocating tensors; estimates never claim guaranteed fit."""
    notes = [
        "Approximation only: architecture-specific buffers, fragmentation and kernel workspaces vary.",
        "The peak estimate is a planning signal, not a guarantee that training will fit.",
    ]
    parameters = estimate_decoder_parameters(model_config)
    if parameters is None:
        notes.append("Model config lacks enough standard decoder fields for a parameter estimate.")
        return FineTuningMemoryEstimate(
            None, None, None, None, None, free_vram_mib, None, None,
            None, None, method, precision, tuple(notes),
        )

    bytes_per_weight = 0.55 if method == "qlora" else (
        4.0 if precision == "fp32" else 2.0
    )
    base_mib = int(parameters * bytes_per_weight / (1024 * 1024))
    hidden = int(
        getattr(model_config, "hidden_size", None)
        or getattr(model_config, "n_embd", 0)
        or 0
    )
    layers = int(
        getattr(model_config, "num_hidden_layers", None)
        or getattr(model_config, "n_layer", 0)
        or 0
    )
    intermediate = int(
        getattr(model_config, "intermediate_size", None)
        or getattr(model_config, "n_inner", 4 * hidden)
        or 4 * hidden
    )
    adapter_parameters = layers * lora_rank * (11 * hidden + 3 * intermediate)
    adapter_optimizer_mib = int(adapter_parameters * 16 / (1024 * 1024))
    activation_factor = 3 if gradient_checkpointing else 8
    activation_bytes = (
        batch_size * sequence_length * hidden * layers
        * (4 if precision == "fp32" else 2) * activation_factor
    )
    activation_mib = int(activation_bytes / (1024 * 1024))
    overhead_mib = max(512, int(base_mib * 0.12))
    peak_mib = base_mib + adapter_optimizer_mib + activation_mib + overhead_mib
    reserve = (
        max(512, int(total_vram_mib * 0.10))
        if total_vram_mib is not None else 512
    )
    available = max(0, free_vram_mib - reserve) if free_vram_mib is not None else None
    weights_fit = base_mib <= available if available is not None else None
    peak_fit = peak_mib <= available if available is not None else None
    if weights_fit is False:
        notes.append("The estimated base weights alone exceed free VRAM after the safety reserve.")
    elif peak_fit is False:
        notes.append("The estimated training peak exceeds available VRAM; reduce sequence or batch size.")
    return FineTuningMemoryEstimate(
        parameters, base_mib, adapter_optimizer_mib, activation_mib, peak_mib,
        free_vram_mib, reserve, available, weights_fit, peak_fit,
        method, precision, tuple(notes),
    )
