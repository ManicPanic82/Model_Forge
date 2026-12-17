"""Deterministic scratch-training loop with resumable atomic checkpoints.

This engine intentionally accepts an already-tokenised one-dimensional tensor.
Dataset/tokenizer orchestration and UI wiring are separate layers.
"""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Callable

from model_forge.training.precision import (
    autocast_context, create_grad_scaler, resolve_precision,
)
from model_forge.training.gpu_monitor import NvidiaSmiMonitor

try:
    import torch
    from torch import Tensor, nn
except ImportError as exc:  # pragma: no cover - optional dependency
    raise ImportError(
        "Scratch training requires PyTorch. Install Model Forge with the "
        "training extra: python -m pip install -e '.[training]'. "
    ) from exc


@dataclass(frozen=True)
class ScratchTrainingConfig:
    max_steps: int = 100
    batch_size: int = 2
    sequence_length: int = 128
    gradient_accumulation_steps: int = 1
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    seed: int = 42
    eval_interval: int = 25
    eval_batches: int = 8
    checkpoint_interval: int = 25
    precision: str = "fp32"
    activation_checkpointing: bool = False

    def validate(self) -> list[str]:
        errors = []
        if self.max_steps < 1:
            errors.append("max_steps must be positive.")
        if self.batch_size < 1:
            errors.append("batch_size must be positive.")
        if self.sequence_length < 2:
            errors.append("sequence_length must be at least 2.")
        if self.gradient_accumulation_steps < 1:
            errors.append("gradient_accumulation_steps must be positive.")
        if self.learning_rate <= 0:
            errors.append("learning_rate must be positive.")
        if self.weight_decay < 0:
            errors.append("weight_decay cannot be negative.")
        if self.max_grad_norm <= 0:
            errors.append("max_grad_norm must be positive.")
        if self.eval_interval < 0 or self.checkpoint_interval < 0:
            errors.append("Evaluation and checkpoint intervals cannot be negative.")
        if self.eval_batches < 1:
            errors.append("eval_batches must be positive.")
        return errors


def _atomic_torch_save(payload: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _sample_batch(
    tokens: Tensor,
    batch_size: int,
    sequence_length: int,
    generator: torch.Generator,
    device: torch.device,
) -> Tensor:
    if tokens.ndim != 1:
        raise ValueError("Token data must be a one-dimensional tensor.")
    if tokens.numel() < sequence_length + 1:
        raise ValueError(
            f"Token data needs at least {sequence_length + 1} tokens for "
            "the configured sequence length."
        )
    starts = torch.randint(
        0, tokens.numel() - sequence_length + 1, (batch_size,), generator=generator
    )
    batch = torch.stack([tokens[int(start):int(start) + sequence_length] for start in starts])
    return batch.to(device=device, dtype=torch.long, non_blocking=True)


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    tokens: Tensor,
    config: ScratchTrainingConfig,
    device: torch.device,
    seed: int | None = None,
) -> float:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(config.seed + 1 if seed is None else seed)
    was_training = model.training
    model.eval()
    losses = []
    try:
        for _ in range(config.eval_batches):
            batch = _sample_batch(
                tokens, config.batch_size, config.sequence_length, generator, device
            )
            output = model(batch, labels=batch)
            if output.loss is None:
                raise RuntimeError("Model did not return a loss for labelled evaluation.")
            losses.append(float(output.loss.detach().cpu()))
    finally:
        model.train(was_training)
    return sum(losses) / len(losses)


def train_scratch_model(
    model: nn.Module,
    train_tokens: Tensor,
    output_dir: str | Path,
    config: ScratchTrainingConfig | None = None,
    validation_tokens: Tensor | None = None,
    device: str | torch.device = "cpu",
    resume_from: str | Path | None = None,
    cancel_event: Any = None,
    progress: Callable[[int, dict[str, Any]], None] | None = None,
    run_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train a decoder on packed token IDs; return metrics and checkpoint path."""
    config = config or ScratchTrainingConfig()
    errors = config.validate()
    if errors:
        raise ValueError("Invalid scratch training configuration: " + "; ".join(errors))
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    integer_types = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    if (
        train_tokens.ndim != 1
        or train_tokens.dtype not in integer_types
        or train_tokens.numel() < config.sequence_length + 1
    ):
        raise ValueError("Training tokens must be a 1-D integer tensor with enough tokens for one batch.")
    if validation_tokens is not None and (
        validation_tokens.ndim != 1
        or validation_tokens.dtype not in integer_types
        or validation_tokens.numel() < config.sequence_length + 1
    ):
        raise ValueError("Validation tokens must be a 1-D integer tensor long enough for evaluation.")
    if target_device.type == "cpu" and any(
        parameter.dtype in (torch.float16, torch.bfloat16) for parameter in model.parameters()
    ):
        raise ValueError("CPU scratch training currently requires float32 model parameters.")

    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "latest_checkpoint.pt"
    metrics_path = output / "metrics.jsonl"
    if resume_from is None and (checkpoint_path.exists() or metrics_path.exists()):
        raise FileExistsError(
            f"Run output already contains training state: {output}. "
            "Choose a new output folder or explicitly resume from a checkpoint."
        )
    model_config = (
        asdict(model.config)
        if hasattr(model, "config") and is_dataclass(model.config)
        else None
    )
    vocab_size = getattr(getattr(model, "config", None), "vocab_size", None)
    if vocab_size is not None:
        for name, stream in (("training", train_tokens), ("validation", validation_tokens)):
            if stream is not None and stream.numel() and (
                int(stream.min()) < 0 or int(stream.max()) >= vocab_size
            ):
                raise ValueError(f"{name.capitalize()} token stream contains IDs outside model vocabulary.")
    precision = resolve_precision(config.precision, target_device, torch_module=torch)
    scaler = create_grad_scaler(precision, target_device, torch_module=torch)
    model.to(target_device)
    if config.activation_checkpointing:
        enable_checkpointing = getattr(model, "gradient_checkpointing_enable", None)
        if not callable(enable_checkpointing):
            raise ValueError("This model does not support activation checkpointing.")
        enable_checkpointing()
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(config.seed)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if target_device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)

    start_step = 0
    history: list[dict[str, Any]] = []
    if resume_from is not None:
        checkpoint = torch.load(
            Path(resume_from), map_location=target_device, weights_only=True
        )
        saved_config = dict(checkpoint.get("config", {}))
        requested_config = asdict(config)
        saved_config.pop("max_steps", None)
        requested_config.pop("max_steps", None)
        if saved_config != requested_config:
            raise ValueError("Resume checkpoint training configuration does not match.")
        if config.max_steps < int(checkpoint["step"]):
            raise ValueError("max_steps cannot be lower than the checkpoint step.")
        if checkpoint.get("model_config") != model_config:
            raise ValueError("Resume checkpoint model architecture does not match.")
        if checkpoint.get("run_metadata") != run_metadata:
            raise ValueError("Resume checkpoint dataset/tokenizer lineage does not match.")
        model.load_state_dict(checkpoint["model"])
        optimiser.load_state_dict(checkpoint["optimiser"])
        if scaler is not None and checkpoint.get("scaler") is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        start_step = int(checkpoint["step"])
        generator.set_state(checkpoint["batch_generator_state"].cpu())
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if target_device.type == "cuda" and checkpoint.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(
                [state.cpu() for state in checkpoint["cuda_rng_state"]]
            )
        history = list(checkpoint.get("history", []))[-2000:]
        # Discard metric rows from work performed after this checkpoint.
        if metrics_path.is_file():
            # Stream the retained history to a temporary file. A long run may
            # have a large metrics log, so never load the whole file into RAM.
            retained_path = metrics_path.with_name(metrics_path.name + ".tmp")
            try:
                with metrics_path.open("r", encoding="utf-8") as source_handle, retained_path.open(
                    "w", encoding="utf-8", newline="\\n"
                ) as retained_handle:
                    for line in source_handle:
                        try:
                            metric = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if int(metric.get("step", 0)) <= start_step:
                            retained_handle.write(json.dumps(metric, sort_keys=True) + "\\n")
                    retained_handle.flush()
                os.replace(retained_path, metrics_path)
            finally:
                retained_path.unlink(missing_ok=True)

    def save_checkpoint(step: int) -> None:
        state = {
            "schema_version": 1,
            "step": step,
            "config": asdict(config),
            "model_config": model_config,
            "run_metadata": run_metadata,
            "model": model.state_dict(),
            "optimiser": optimiser.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "batch_generator_state": generator.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if target_device.type == "cuda" else None,
            "history": history,
        }
        _atomic_torch_save(state, checkpoint_path)

    model.train()
    cancelled = False
    last_loss = float("nan")
    last_completed_step = start_step
    if target_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target_device)
    metrics_handle = metrics_path.open("a", encoding="utf-8")
    gpu_monitor = NvidiaSmiMonitor() if target_device.type == "cuda" else None
    if gpu_monitor is not None:
        gpu_monitor.start()
    run_started = time.perf_counter()
    try:
        for step in range(start_step + 1, config.max_steps + 1):
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            if target_device.type == "cuda":
                torch.cuda.synchronize(target_device)
            step_started = time.perf_counter()
            optimiser.zero_grad(set_to_none=True)
            accumulated_loss = 0.0
            for _ in range(config.gradient_accumulation_steps):
                batch = _sample_batch(
                    train_tokens, config.batch_size, config.sequence_length, generator, target_device
                )
                with autocast_context(precision, target_device, torch_module=torch):
                    result = model(batch, labels=batch)
                if result.loss is None:
                    raise RuntimeError("Model did not return a loss for labelled training.")
                scaled_loss = result.loss / config.gradient_accumulation_steps
                if scaler is not None:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                accumulated_loss += float(result.loss.detach().cpu())
            if scaler is not None:
                scaler.unscale_(optimiser)
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            if scaler is not None:
                scaler.step(optimiser)
                scaler.update()
            else:
                optimiser.step()
            if target_device.type == "cuda":
                torch.cuda.synchronize(target_device)
            step_seconds = max(time.perf_counter() - step_started, 1e-9)
            last_completed_step = step
            last_loss = accumulated_loss / config.gradient_accumulation_steps
            tokens_per_step = (
                config.batch_size * (config.sequence_length - 1)
                * config.gradient_accumulation_steps
            )
            metrics: dict[str, Any] = {
                "step": step,
                "train_loss": last_loss,
                "step_seconds": step_seconds,
                "tokens_per_second": tokens_per_step / step_seconds,
                "gradient_norm": float(grad_norm.detach().cpu()),
                "learning_rate": float(optimiser.param_groups[0]["lr"]),
                "precision": precision.selected,
                "activation_checkpointing": int(config.activation_checkpointing),
            }
            if target_device.type == "cuda":
                metrics["gpu_memory_allocated_bytes"] = int(torch.cuda.memory_allocated(target_device))
                metrics["gpu_memory_reserved_bytes"] = int(torch.cuda.memory_reserved(target_device))
                metrics["gpu_peak_memory_allocated_bytes"] = int(
                    torch.cuda.max_memory_allocated(target_device)
                )
                if gpu_monitor is not None:
                    gpu_snapshot = gpu_monitor.snapshot()
                    if gpu_snapshot:
                        metrics["gpu_devices"] = gpu_snapshot
            if validation_tokens is not None and config.eval_interval and (
                step % config.eval_interval == 0 or step == config.max_steps
            ):
                metrics["validation_loss"] = evaluate_loss(
                    model, validation_tokens, config, target_device, seed=config.seed + step
                )
            elapsed_seconds = max(time.perf_counter() - run_started, 0.0)
            completed_this_run = step - start_step
            average_wall_step = elapsed_seconds / max(1, completed_this_run)
            metrics["elapsed_seconds"] = elapsed_seconds
            metrics["eta_seconds"] = max(0, config.max_steps - step) * average_wall_step
            history.append(metrics)
            if len(history) > 2000:
                del history[:1000]
            metrics_handle.write(json.dumps(metrics, sort_keys=True) + "\n")
            metrics_handle.flush()
            if progress is not None:
                progress(step, metrics)
            if config.checkpoint_interval and step % config.checkpoint_interval == 0:
                save_checkpoint(step)

    finally:
        metrics_handle.close()
        if gpu_monitor is not None:
            gpu_monitor.stop()
    save_checkpoint(last_completed_step)
    return {
        "status": "cancelled" if cancelled else "completed",
        "step": last_completed_step,
        "train_loss": last_loss,
        "checkpoint": checkpoint_path,
        "metrics": metrics_path,
        "history": history,
        "run_metadata": run_metadata,
    }
