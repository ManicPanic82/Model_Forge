"""One-step scratch-training preflight on the selected device.

This deliberately runs a disposable model through forward, backward and one
optimizer update before a long job. It measures the real selected shape and
precision without touching the user's training checkpoint or model weights.
"""
from __future__ import annotations

import gc
from typing import Any

from model_forge.training.advisor import verify_preflight
from model_forge.training.precision import (
    autocast_context, create_grad_scaler, resolve_precision,
)


def run_scratch_preflight(
    model_config: Any,
    training_config: Any,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Run a disposable synthetic training step and report measured peak memory."""
    import torch

    from model_forge.models.decoder import ForgeDecoderForCausalLM

    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Preflight requested CUDA, but CUDA is unavailable.")
    if target.type == "cuda":
        free_before, total = torch.cuda.mem_get_info(target)
        torch.cuda.reset_peak_memory_stats(target)
    else:
        free_before = total = 0

    model = optimiser = tokens = scaler = None
    try:
        model = ForgeDecoderForCausalLM(model_config).to(target)
        if training_config.activation_checkpointing:
            model.gradient_checkpointing_enable()
        decision = resolve_precision(
            training_config.precision, target, torch_module=torch
        )
        scaler = create_grad_scaler(decision, torch_module=torch)
        optimiser = torch.optim.AdamW(
            model.parameters(),
            lr=training_config.learning_rate,
            weight_decay=training_config.weight_decay,
        )
        tokens = torch.randint(
            0, model_config.vocab_size,
            (training_config.batch_size, training_config.sequence_length),
            device=target, dtype=torch.long,
        )
        model.train()
        optimiser.zero_grad(set_to_none=True)
        with autocast_context(decision, target, torch_module=torch):
            output = model(tokens, labels=tokens)
        if output.loss is None or not bool(torch.isfinite(output.loss.detach())):
            raise RuntimeError("Preflight produced a missing or non-finite loss.")
        if scaler is not None:
            scaler.scale(output.loss).backward()
            scaler.unscale_(optimiser)
        else:
            output.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), training_config.max_grad_norm)
        if scaler is not None:
            scaler.step(optimiser)
            scaler.update()
        else:
            optimiser.step()
        if target.type == "cuda":
            torch.cuda.synchronize(target)
            peak = torch.cuda.max_memory_allocated(target) / (1024 ** 2)
            free_mib = free_before / (1024 ** 2)
            total_mib = total / (1024 ** 2)
            result = verify_preflight(
                peak_allocated_mib=peak,
                free_memory_before_mib=free_mib,
                total_memory_mib=total_mib,
            )
            result.update({
                "device": str(target),
                "device_name": torch.cuda.get_device_name(target),
                "compute_capability": list(torch.cuda.get_device_capability(target)),
                "precision": decision.selected,
                "activation_checkpointing": bool(training_config.activation_checkpointing),
                "batch_size": training_config.batch_size,
                "sequence_length": training_config.sequence_length,
            })
            if not result["passed"]:
                raise RuntimeError(
                    "Training preflight completed, but its measured peak plus safety "
                    "reserve exceeds the free VRAM observed at preflight start. "
                    + result["rationale"]
                )
            return result
        return {
            "evidence": "preflight_verified",
            "passed": True,
            "device": str(target),
            "precision": decision.selected,
            "activation_checkpointing": bool(training_config.activation_checkpointing),
            "batch_size": training_config.batch_size,
            "sequence_length": training_config.sequence_length,
            "rationale": "A disposable CPU forward/backward/optimizer step completed.",
        }
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            raise RuntimeError(
                "Training preflight ran out of memory before the real job started. "
                "Reduce batch size or context, enable activation checkpointing, or "
                "close other GPU workloads. No training checkpoint was changed."
            ) from exc
        raise
    finally:
        del tokens, optimiser, model, scaler
        gc.collect()
        if target.type == "cuda":
            torch.cuda.empty_cache()
