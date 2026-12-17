"""Validated decoder-only model configuration and resource estimates."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    architecture: str = "forge_decoder_v1"
    vocab_size: int = 8192
    hidden_size: int = 320
    num_hidden_layers: int = 6
    num_attention_heads: int = 5
    num_key_value_heads: int = 1
    intermediate_size: int = 896
    max_position_embeddings: int = 2048
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = True
    dtype: str = "float32"
    tokenizer_sha256: str | None = None

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.architecture != "forge_decoder_v1":
            errors.append("Unsupported architecture identifier.")
        if self.vocab_size < 256:
            errors.append("Vocabulary size must be at least 256.")
        if self.hidden_size < 64:
            errors.append("Hidden size must be at least 64.")
        if self.num_hidden_layers < 1 or self.num_hidden_layers > 256:
            errors.append("Layer count must be between 1 and 256.")
        if self.num_attention_heads < 1:
            errors.append("Attention head count must be positive.")
        elif self.hidden_size % self.num_attention_heads:
            errors.append("Hidden size must be divisible by the attention head count.")
        if self.num_key_value_heads < 1:
            errors.append("Key/value head count must be positive.")
        elif self.num_attention_heads % self.num_key_value_heads:
            errors.append("Attention heads must be divisible by key/value heads (GQA).")
        if self.num_attention_heads > 0 and self.hidden_size >= self.num_attention_heads and self.hidden_size % self.num_attention_heads == 0:
            if self.head_dim % 2:
                errors.append("RoPE requires an even attention head dimension.")
        if self.intermediate_size < 1:
            errors.append("Intermediate size must be positive.")
        if self.max_position_embeddings < 128:
            errors.append("Context length must be at least 128 tokens.")
        if self.max_position_embeddings > 1_048_576:
            errors.append("Context length exceeds the supported configuration limit.")
        if self.rope_theta <= 0:
            errors.append("RoPE theta must be positive.")
        if self.rms_norm_eps <= 0:
            errors.append("RMSNorm epsilon must be positive.")
        if self.dtype not in {"float32", "float16", "bfloat16"}:
            errors.append("Dtype must be float32, float16 or bfloat16.")
        if self.tokenizer_sha256 is not None and (
            not isinstance(self.tokenizer_sha256, str)
            or len(self.tokenizer_sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.tokenizer_sha256.lower())
        ):
            errors.append("Tokenizer SHA-256 must be a 64-character hexadecimal digest.")
        return errors

    def parameter_count(self) -> int:
        if self.validate():
            raise ValueError("Cannot estimate an invalid model configuration.")
        head_dim = self.hidden_size // self.num_attention_heads
        kv_width = self.num_key_value_heads * head_dim
        embedding = self.vocab_size * self.hidden_size
        attention_per_layer = (
            self.hidden_size * self.hidden_size
            + 2 * self.hidden_size * kv_width
            + self.hidden_size * self.hidden_size
        )
        swiglu_per_layer = 3 * self.hidden_size * self.intermediate_size
        norms_per_layer = 2 * self.hidden_size
        final_norm = self.hidden_size
        lm_head = 0 if self.tie_word_embeddings else embedding
        return embedding + self.num_hidden_layers * (
            attention_per_layer + swiglu_per_layer + norms_per_layer
        ) + final_norm + lm_head

    def resource_estimate(self) -> dict[str, int | float]:
        parameters = self.parameter_count()
        element_bytes = {"float32": 4, "float16": 2, "bfloat16": 2}[self.dtype]
        weights = parameters * element_bytes
        gradients = weights
        optimizer = parameters * 8
        master_weights = parameters * 4 if self.dtype != "float32" else 0
        return {
            "parameters": parameters,
            "weights_bytes": weights,
            "full_training_static_bytes": weights + gradients + optimizer + master_weights,
            "weights_gib": weights / (1024 ** 3),
            "full_training_static_gib": (weights + gradients + optimizer + master_weights) / (1024 ** 3),
        }

    def save(self, path: str | Path) -> Path:
        errors = self.validate()
        if errors:
            raise ValueError("; ".join(errors))
        destination = Path(path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": 1, **asdict(self)}
        destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "ModelConfig":
        payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Model configuration must be a JSON object.")
        schema_version = payload.pop("schema_version", 1)
        if schema_version != 1:
            raise ValueError(f"Unsupported model configuration schema version: {schema_version!r}.")
        allowed = {item.name for item in fields(cls)}
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise ValueError("Model configuration contains unknown fields: " + ", ".join(unknown))
        config = cls(**payload)
        errors = config.validate()
        if errors:
            raise ValueError("; ".join(errors))
        return config


def forge_001_config() -> ModelConfig:
    """Small scratch-training architecture near the initial 10M parameter target."""
    return ModelConfig()
