"""Repeatable CUDA workload matrix for precision and activation-checkpointing.

Run from the repository root:
    python scripts/benchmark_matrix.py --device cuda:0 --output benchmark-matrix.json

The default sweep is deliberately bounded. Expand dimensions explicitly when
you are ready for a longer run. OOM/unsupported cases are recorded and skipped.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import itertools
import json
import statistics
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import torch

from model_forge.models.config import ModelConfig
from model_forge.models.decoder import ForgeDecoderForCausalLM
from model_forge.training.precision import (
    autocast_context, create_grad_scaler, resolve_precision,
)


MODEL_PRESETS = {
    "9m": ModelConfig(),
    "25m": ModelConfig(
        vocab_size=8192, hidden_size=512, num_hidden_layers=8,
        num_attention_heads=8, num_key_value_heads=2,
        intermediate_size=1365, max_position_embeddings=2048,
    ),
    "50m": ModelConfig(
        vocab_size=8192, hidden_size=640, num_hidden_layers=10,
        num_attention_heads=10, num_key_value_heads=2,
        intermediate_size=1792, max_position_embeddings=4096,
    ),
}


def _gpu_snapshot() -> dict[str, Any]:
    """Best-effort physical GPU telemetry; never maps CUDA indices to row order."""
    command = [
        "nvidia-smi",
        "--query-gpu=uuid,utilization.gpu,temperature.gpu,power.draw,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=3, check=False
        )
        if completed.returncode:
            return {"available": False, "reason": "nvidia-smi query failed"}
        devices = []
        for row in completed.stdout.splitlines():
            fields = [field.strip() for field in row.split(",")]
            if len(fields) != 6:
                continue
            devices.append({
                "uuid": fields[0],
                "utilization_percent": _number(fields[1]),
                "temperature_c": _number(fields[2]),
                "power_w": _number(fields[3]),
                "memory_used_mib": _number(fields[4]),
                "memory_total_mib": _number(fields[5]),
            })
        return {"available": True, "devices": devices}
    except (OSError, subprocess.SubprocessError):
        return {"available": False, "reason": "nvidia-smi unavailable"}


def _number(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class _UtilisationSampler:
    def __init__(self, interval: float = 1.0) -> None:
        self.interval = interval
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            snapshot = _gpu_snapshot()
            if snapshot.get("available"):
                self.samples.extend(snapshot.get("devices", []))
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join(timeout=3)


def _run_once(
    config: ModelConfig, *, device: torch.device, precision_name: str,
    checkpointing: bool, steps: int, warmup: int, batch_size: int,
    sequence_length: int, seed: int,
) -> dict[str, Any]:
    decision = resolve_precision(precision_name, device, torch_module=torch)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = ForgeDecoderForCausalLM(config).to(device)
    model.gradient_checkpointing_enable() if checkpointing else model.gradient_checkpointing_disable()
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scaler = create_grad_scaler(decision, torch_module=torch)
    tokens = torch.randint(
        0, config.vocab_size, (batch_size, sequence_length),
        device=device, dtype=torch.long,
    )
    model.train()

    def step() -> float:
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
        return float(output.loss.detach().float().cpu())

    try:
        for _ in range(warmup):
            step()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        losses: list[float] = []
        started = time.perf_counter()
        with _UtilisationSampler() as sampler:
            for _ in range(steps):
                losses.append(step())
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        predicted_tokens = steps * batch_size * (sequence_length - 1)
        return {
            "status": "completed",
            "precision": precision_name,
            "activation_checkpointing": checkpointing,
            "steps": steps,
            "warmup_steps": warmup,
            "batch_size": batch_size,
            "sequence_length": sequence_length,
            "elapsed_seconds": elapsed,
            "tokens_per_second": predicted_tokens / max(elapsed, 1e-9),
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
            "final_loss": losses[-1],
            "loss_finite": all(torch.isfinite(torch.tensor(losses)).tolist()),
            "gpu_utilisation_samples": sampler.samples,
        }
    finally:
        del tokens, optimiser, model
        if scaler is not None:
            del scaler
        gc.collect()
        torch.cuda.empty_cache()


def _parse_csv(value: str, allowed: set[str] | None = None) -> list[str]:
    values = [part.strip().lower() for part in value.split(",") if part.strip()]
    if not values or (allowed is not None and any(item not in allowed for item in values)):
        raise argparse.ArgumentTypeError(f"Invalid comma-separated values: {value}")
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model-sizes", default="9m,25m",
                        help="Comma-separated presets: 9m,25m,50m")
    parser.add_argument("--sequence-lengths", default="128,256,512")
    parser.add_argument("--batch-sizes", default="1,2")
    parser.add_argument("--precisions", default="fp32,fp16")
    parser.add_argument("--checkpointing", default="off,on",
                        help="Comma-separated values: off,on")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("benchmark-matrix.json"))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable; this matrix requires a CUDA GPU.")
    device = torch.device(args.device)
    if device.type != "cuda":
        parser.error("Choose a CUDA device, for example cuda:0.")
    if min(args.steps, args.repeats) < 1 or args.warmup < 0:
        parser.error("Steps and repeats must be positive; warmup cannot be negative.")

    try:
        sizes = _parse_csv(args.model_sizes, set(MODEL_PRESETS))
        lengths = [int(v) for v in _parse_csv(args.sequence_lengths)]
        batches = [int(v) for v in _parse_csv(args.batch_sizes)]
        precisions = _parse_csv(args.precisions, {"fp32", "fp16"})
        checkpoint_modes = _parse_csv(args.checkpointing, {"off", "on"})
    except (ValueError, argparse.ArgumentTypeError) as exc:
        parser.error(str(exc))
    if any(v < 128 or v > 4096 for v in lengths):
        parser.error("Sequence lengths must be between 128 and 4096.")
    if any(v < 1 or v > 16 for v in batches):
        parser.error("Batch sizes must be between 1 and 16.")

    report: dict[str, Any] = {
        "device": torch.cuda.get_device_name(device),
        "compute_capability": list(torch.cuda.get_device_capability(device)),
        "torch_version": torch.__version__,
        "seed": args.seed,
        "steps": args.steps,
        "warmup_steps": args.warmup,
        "repeats": args.repeats,
        "initial_gpu_snapshot": _gpu_snapshot(),
        "model_presets": {},
        "cases": [],
    }
    for size in sizes:
        config = MODEL_PRESETS[size]
        report["model_presets"][size] = {
            "parameters": config.parameter_count(),
            "hidden_size": config.hidden_size,
            "layers": config.num_hidden_layers,
            "intermediate_size": config.intermediate_size,
            "config": asdict(config),
        }
        for length, batch, precision, checkpoint_mode in itertools.product(
            lengths, batches, precisions, checkpoint_modes
        ):
            case: dict[str, Any] = {
                "model_size": size, "parameters": config.parameter_count(),
                "sequence_length": length, "batch_size": batch,
                "precision": precision, "activation_checkpointing": checkpoint_mode == "on",
                "repetitions": [],
            }
            if length > config.max_position_embeddings:
                case["status"] = "skipped"
                case["reason"] = "sequence length exceeds model context"
                report["cases"].append(case)
                continue
            for repeat in range(args.repeats):
                try:
                    result = _run_once(
                        config, device=device, precision_name=precision,
                        checkpointing=checkpoint_mode == "on",
                        steps=args.steps, warmup=args.warmup,
                        batch_size=batch, sequence_length=length,
                        seed=args.seed + repeat,
                    )
                    case["repetitions"].append(result)
                except (ValueError, RuntimeError) as exc:
                    message = str(exc)
                    case["repetitions"].append({
                        "status": "skipped",
                        "reason": message[:500],
                    })
                    if "out of memory" in message.lower():
                        gc.collect()
                        torch.cuda.empty_cache()
                        break
            successful = [
                item for item in case["repetitions"] if item.get("status") == "completed"
            ]
            if successful:
                case["status"] = "completed"
                for metric in ("tokens_per_second", "peak_allocated_mib", "final_loss"):
                    values = [float(item[metric]) for item in successful]
                    case[f"median_{metric}"] = statistics.median(values)
                case["all_losses_finite"] = all(item["loss_finite"] for item in successful)
                case["successful_repeats"] = len(successful)
            else:
                case["status"] = "skipped"
                case["reason"] = case["repetitions"][-1].get("reason", "no successful repetitions")
            report["cases"].append(case)
            print(json.dumps({
                "case": len(report["cases"]), "model": size,
                "sequence": length, "batch": batch, "precision": precision,
                "checkpointing": checkpoint_mode, "status": case["status"],
                "median_tokens_per_second": case.get("median_tokens_per_second"),
                "median_peak_mib": case.get("median_peak_allocated_mib"),
            }), flush=True)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    report["completed_cases"] = sum(c["status"] == "completed" for c in report["cases"])
    report["skipped_cases"] = sum(c["status"] == "skipped" for c in report["cases"])
    report["final_gpu_snapshot"] = _gpu_snapshot()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}: {report['completed_cases']} completed, "
          f"{report['skipped_cases']} skipped cases.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
