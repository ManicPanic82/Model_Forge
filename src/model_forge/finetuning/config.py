"""Validated, serialisable configuration for supervised fine-tuning."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


_HUB_REVISION = re.compile(r"^[0-9a-fA-F]{40}$")
_ALLOWED_BACKENDS = {"trl", "unsloth"}
_ALLOWED_METHODS = {"lora", "qlora"}
_ALLOWED_PRECISIONS = {"fp32", "fp16", "bf16"}


@dataclass(frozen=True)
class FineTuningConfig:
    """Inputs for one SFT run. The base model is never modified in place."""

    base_model: str
    train_dataset: Path
    output_dir: Path
    revision: str | None = None
    validation_dataset: Path | None = None
    dataset_manifest_path: Path | None = None
    backend: str = "trl"
    method: str = "lora"
    device_index: int = 0
    max_seq_length: int = 512
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 1e-4
    num_train_epochs: float = 1.0
    max_steps: int = 100
    logging_steps: int = 1
    save_steps: int = 50
    eval_steps: int = 50
    precision: str = "fp16"
    gradient_checkpointing: bool = True
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = field(
        default_factory=lambda: (
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        )
    )
    assistant_only_loss: bool = False
    packing: bool = False
    seed: int = 42
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not isinstance(self.base_model, str) or not self.base_model.strip():
            errors.append("A Hub model ID or local base-model directory is required.")
        else:
            base_path = Path(self.base_model).expanduser()
            if base_path.exists() and not base_path.is_dir():
                errors.append("A local base model must be a directory containing config and weights.")
            elif not base_path.exists() and (
                not self.revision or not _HUB_REVISION.fullmatch(self.revision)
            ):
                errors.append(
                    "Hub models require an immutable 40-character commit revision."
                )
        if self.backend not in _ALLOWED_BACKENDS:
            errors.append("Backend must be 'trl' or 'unsloth'.")
        if self.method not in _ALLOWED_METHODS:
            errors.append("Method must be 'lora' or 'qlora'; full fine-tuning is not enabled yet.")
        if self.device_index < 0:
            errors.append("CUDA device index cannot be negative.")
        if not 128 <= self.max_seq_length <= 131072:
            errors.append("Maximum sequence length must be between 128 and 131072.")
        if self.per_device_train_batch_size < 1 or self.per_device_eval_batch_size < 1:
            errors.append("Per-device batch sizes must be positive.")
        if self.gradient_accumulation_steps < 1:
            errors.append("Gradient accumulation steps must be positive.")
        if not 0 < self.learning_rate <= 0.1:
            errors.append("Learning rate must be greater than zero and no more than 0.1.")
        if not math.isfinite(self.num_train_epochs) or self.num_train_epochs <= 0:
            errors.append("Training epochs must be a finite value greater than zero.")
        if self.max_steps == 0 or self.max_steps < -1:
            errors.append("Maximum steps must be -1 (epoch-based) or a positive integer.")
        if self.logging_steps < 1 or self.save_steps < 1 or self.eval_steps < 1:
            errors.append("Logging, save and evaluation intervals must be positive.")
        if self.precision not in _ALLOWED_PRECISIONS:
            errors.append("Precision must be fp32, fp16 or bf16.")
        if self.method == "qlora" and self.precision == "fp32":
            errors.append("QLoRA requires FP16 or BF16 compute precision.")
        if not 1 <= self.lora_rank <= 256:
            errors.append("LoRA rank must be between 1 and 256.")
        if self.lora_alpha < 1:
            errors.append("LoRA alpha must be positive.")
        if not math.isfinite(self.lora_dropout) or not 0 <= self.lora_dropout < 1:
            errors.append("LoRA dropout must be in the range [0, 1).")
        if not self.target_modules or any(
            not isinstance(item, str) or not item.strip() for item in self.target_modules
        ):
            errors.append("At least one non-empty LoRA target module is required.")
        if self.seed < 0:
            errors.append("Random seed cannot be negative.")
        if not math.isfinite(self.warmup_ratio) or not 0 <= self.warmup_ratio < 1:
            errors.append("Warmup ratio must be in the range [0, 1).")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            errors.append("Weight decay must be a finite non-negative value.")
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0:
            errors.append("Maximum gradient norm must be a finite positive value.")

        train_path = Path(self.train_dataset).expanduser()
        if train_path.suffix.lower() not in {".jsonl", ".ndjson"} or not train_path.is_file():
            errors.append("Training data must be an existing canonical JSONL/NDJSON split.")
        validation_path = (
            Path(self.validation_dataset).expanduser()
            if self.validation_dataset is not None else None
        )
        if validation_path is not None:
            if validation_path.suffix.lower() not in {".jsonl", ".ndjson"} or not validation_path.is_file():
                errors.append("Validation data must be an existing canonical JSONL/NDJSON split.")
            elif train_path.resolve() == validation_path.resolve():
                errors.append("Training and validation data must be different files.")

        if self.dataset_manifest_path is not None:
            source_manifest_path = Path(self.dataset_manifest_path).expanduser()
            if not source_manifest_path.is_file():
                errors.append("The prepared dataset manifest does not exist.")
            else:
                try:
                    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
                    splits = source_manifest.get("splits", {})
                    train_info = splits.get("train") if isinstance(splits, dict) else None
                    if not isinstance(train_info, dict) or not train_info.get("path"):
                        errors.append("Dataset manifest does not identify its training split.")
                    else:
                        expected_train = (source_manifest_path.parent / train_info["path"]).resolve()
                        if train_path.resolve() != expected_train:
                            errors.append("Fine-tuning training data must be the manifest's train split.")
                    if validation_path is not None and isinstance(splits, dict):
                        validation_info = splits.get("validation")
                        test_info = splits.get("test")
                        expected_validation = (
                            (source_manifest_path.parent / validation_info["path"]).resolve()
                            if isinstance(validation_info, dict) and validation_info.get("path")
                            else None
                        )
                        expected_test = (
                            (source_manifest_path.parent / test_info["path"]).resolve()
                            if isinstance(test_info, dict) and test_info.get("path")
                            else None
                        )
                        if expected_test is not None and validation_path.resolve() == expected_test:
                            errors.append("The test split is reserved for final evaluation and cannot be used for training.")
                        elif expected_validation is None or validation_path.resolve() != expected_validation:
                            errors.append("Fine-tuning evaluation data must be the manifest's validation split.")
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    errors.append(f"Prepared dataset manifest could not be validated: {exc}")

        output_path = Path(self.output_dir).expanduser()
        if str(self.output_dir).strip() in {"", "."}:
            errors.append("A dedicated fine-tuning output directory is required.")
        else:
            base_path = Path(self.base_model).expanduser()
            if base_path.exists():
                resolved_base = base_path.resolve()
                resolved_output = output_path.resolve()
                if resolved_output == resolved_base or resolved_base in resolved_output.parents:
                    errors.append("The output directory must not be inside the base-model directory.")
        return errors

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        for key in ("train_dataset", "output_dir", "validation_dataset", "dataset_manifest_path"):
            value = values[key]
            values[key] = str(value) if value is not None else None
        values["target_modules"] = list(self.target_modules)
        return values

    def save(self, path: str | Path) -> Path:
        errors = self.validate()
        if errors:
            raise ValueError("; ".join(errors))
        destination = Path(path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(destination)
        return destination

    @classmethod
    def load(cls, path: str | Path) -> FineTuningConfig:
        source = Path(path).expanduser().resolve()
        data = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Fine-tuning configuration must be a JSON object.")
        data["train_dataset"] = Path(data["train_dataset"])
        data["output_dir"] = Path(data["output_dir"])
        if data.get("validation_dataset"):
            data["validation_dataset"] = Path(data["validation_dataset"])
        else:
            data["validation_dataset"] = None
        if data.get("dataset_manifest_path"):
            data["dataset_manifest_path"] = Path(data["dataset_manifest_path"])
        else:
            data["dataset_manifest_path"] = None
        data["target_modules"] = tuple(data.get("target_modules", ()))
        config = cls(**data)
        errors = config.validate()
        if errors:
            raise ValueError("; ".join(errors))
        return config
