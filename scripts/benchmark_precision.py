"""Controlled FP32 versus FP16 scratch-decoder benchmark on one CUDA device.

Run from the repository root after installing the training extra:
    python scripts/benchmark_precision.py --device cuda:0
The script does not change global defaults or save model weights.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from model_forge.models.config import ModelConfig
from model_forge.models.decoder import ForgeDecoderForCausalLM
from model_forge.training.precision import (
    autocast_context, create_grad_scaler, resolve_precision,
)


def benchmark(
    config: ModelConfig,
    *,
    device: torch.device,
    precision_name: str,
    steps: int,
    warmup: int,
    batch_size: int,
    sequence_length: int,
    seed: int,
) -> dict:
    decision = resolve_precision(precision_name, device, torch_module=torch)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = ForgeDecoderForCausalLM(config).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scaler = create_grad_scaler(decision, torch_module=torch)
    tokens = torch.randint(
        0, config.vocab_size, (batch_size, sequence_length),
        device=device, dtype=torch.long,
    )

    model.train()
    for _ in range(warmup):
        optimiser.zero_grad(set_to_none=True)
        with autocast_context(decision, device, torch_module=torch):
            output = model(tokens, labels=tokens)
        if scaler is not None:
            scaler.scale(output.loss).backward()
            scaler.unscale_(optimiser)
        else:
            output.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler is not None:
            scaler.step(optimiser)
            scaler.update()
        else:
            optimiser.step()

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    losses = []
    for _ in range(steps):
        optimiser.zero_grad(set_to_none=True)
        with autocast_context(decision, device, torch_module=torch):
            output = model(tokens, labels=tokens)
        if scaler is not None:
            scaler.scale(output.loss).backward()
            scaler.unscale_(optimiser)
        else:
            output.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler is not None:
            scaler.step(optimiser)
            scaler.update()
        else:
            optimiser.step()
        losses.append(float(output.loss.detach().float().cpu()))
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    predicted_tokens = steps * batch_size * (sequence_length - 1)
    return {
        "precision": precision_name,
        "steps": steps,
        "warmup_steps": warmup,
        "batch_size": batch_size,
        "sequence_length": sequence_length,
        "elapsed_seconds": elapsed,
        "tokens_per_second": predicted_tokens / max(elapsed, 1e-9),
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
        "final_loss": losses[-1],
        "loss_finite": all(torch.isfinite(torch.tensor(losses))),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable; this benchmark requires a CUDA GPU.")
    if args.steps < 1 or args.warmup < 0 or args.batch_size < 1 or args.sequence_length < 2:
        parser.error("Steps, batch size and sequence length must be positive; warmup cannot be negative.")
    device = torch.device(args.device)
    if device.type != "cuda":
        parser.error("Choose a CUDA device, for example cuda:0.")
    if args.sequence_length > 8192:
        parser.error("Sequence length exceeds the benchmark safety limit of 8192.")

    config = ModelConfig.load(args.model_config) if args.model_config else ModelConfig()
    if config.dtype != "float32":
        parser.error("Use an FP32 architecture config; the benchmark controls autocast precision.")
    if args.sequence_length > config.max_position_embeddings:
        parser.error("Sequence length exceeds the model context window.")

    properties = torch.cuda.get_device_properties(device)
    report = {
        "device": torch.cuda.get_device_name(device),
        "compute_capability": list(torch.cuda.get_device_capability(device)),
        "torch_version": torch.__version__,
        "config_parameters": config.parameter_count(),
        "results": [],
    }
    for mode in ("fp32", "fp16"):
        try:
            report["results"].append(benchmark(
                config, device=device, precision_name=mode,
                steps=args.steps, warmup=args.warmup,
                batch_size=args.batch_size, sequence_length=args.sequence_length,
                seed=args.seed,
            ))
        except (ValueError, RuntimeError) as exc:
            report["results"].append({"precision": mode, "skipped": str(exc)})

    if len(report["results"]) == 2:
        fp32, fp16 = report["results"]
        if "tokens_per_second" in fp32 and "tokens_per_second" in fp16:
            report["fp16_speedup_ratio"] = (
                fp16["tokens_per_second"] / fp32["tokens_per_second"]
            )
            report["peak_memory_reduction_percent"] = (
                100.0 * (fp32["peak_allocated_mib"] - fp16["peak_allocated_mib"])
                / max(fp32["peak_allocated_mib"], 1e-9)
            )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
