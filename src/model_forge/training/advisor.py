"""Evidence-based training recommendations from measured workload matrices.

The advisor never treats static estimates as proof that a workload will fit.
A measured recommendation requires an exact architecture, GPU, context and
precision match, plus a live VRAM reserve and disposable runtime preflight.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any


_ARCHITECTURE_KEYS = (
    "architecture", "vocab_size", "hidden_size", "num_hidden_layers",
    "num_attention_heads", "num_key_value_heads", "intermediate_size",
    "max_position_embeddings", "rope_theta", "rms_norm_eps",
    "tie_word_embeddings", "dtype",
)


def architecture_fingerprint(config: Any) -> str:
    """Return a stable fingerprint of every architecture field affecting the run."""
    values = asdict(config) if is_dataclass(config) else dict(config)
    missing = [key for key in _ARCHITECTURE_KEYS if key not in values]
    if missing:
        raise ValueError("Architecture configuration is incomplete: " + ", ".join(missing))
    return json.dumps(
        {key: values[key] for key in _ARCHITECTURE_KEYS},
        sort_keys=True, separators=(",", ":"),
    )


@dataclass(frozen=True)
class BenchmarkRecord:
    device_name: str
    compute_capability: tuple[int, int]
    model_parameters: int
    architecture_fingerprint: str | None
    sequence_length: int
    batch_size: int
    precision: str
    activation_checkpointing: bool
    tokens_per_second: float
    peak_allocated_mib: float
    successful_repeats: int
    all_losses_finite: bool


@dataclass(frozen=True)
class TrainingRecommendation:
    evidence: str
    safe_to_launch: bool
    device_name: str
    compute_capability: tuple[int, int]
    model_parameters: int
    sequence_length: int
    batch_size: int | None
    precision: str
    activation_checkpointing: bool | None
    tokens_per_second: float | None
    peak_allocated_mib: float | None
    safety_reserve_mib: float | None
    static_training_floor_mib: float | None
    rationale: str
    alternatives: tuple[dict[str, Any], ...] = ()


def load_benchmark_records(paths: str | Path | list[str | Path] | tuple[str | Path, ...]) -> tuple[dict[str, Any], list[BenchmarkRecord]]:
    """Load and combine completed cases from one or more matrix JSON reports."""
    sources = [paths] if isinstance(paths, (str, Path)) else list(paths)
    if not sources:
        raise ValueError("Choose at least one benchmark report.")
    records: list[BenchmarkRecord] = []
    report_metadata: list[dict[str, Any]] = []
    for item in sources:
        source = Path(item).expanduser()
        payload = json.loads(source.read_text(encoding="utf-8"))
        device_name = str(payload.get("device", "")).strip()
        capability = payload.get("compute_capability", ())
        if not device_name or not isinstance(capability, list) or len(capability) != 2:
            raise ValueError(f"Benchmark report is missing device name or compute capability: {source}")
        cc = (int(capability[0]), int(capability[1]))
        report_metadata.append({"path": str(source), "device": device_name, "compute_capability": list(cc)})
        presets = payload.get("model_presets", {})
        for case in payload.get("cases", []):
            if case.get("status") != "completed":
                continue
            try:
                preset = presets.get(case.get("model_size"), {})
                preset_config = preset.get("config")
                fingerprint = architecture_fingerprint(preset_config) if preset_config else None
                repetitions = [
                    float(rep["peak_allocated_mib"])
                    for rep in case.get("repetitions", [])
                    if rep.get("status") == "completed" and rep.get("peak_allocated_mib") is not None
                ]
                successful_repeats = int(case.get("successful_repeats", 0))
                record = BenchmarkRecord(
                    device_name=device_name,
                    compute_capability=cc,
                    model_parameters=int(case["parameters"]),
                    architecture_fingerprint=fingerprint,
                    sequence_length=int(case["sequence_length"]),
                    batch_size=int(case["batch_size"]),
                    precision=str(case["precision"]).lower(),
                    activation_checkpointing=bool(case["activation_checkpointing"]),
                    tokens_per_second=float(case["median_tokens_per_second"]),
                    peak_allocated_mib=max(repetitions or [float(case["median_peak_allocated_mib"])]),
                    successful_repeats=successful_repeats,
                    all_losses_finite=bool(case.get("all_losses_finite", False)),
                )
            except (KeyError, TypeError, ValueError):
                continue
            if (
                record.model_parameters > 0
                and record.sequence_length > 0
                and record.batch_size > 0
                and record.tokens_per_second > 0
                and record.peak_allocated_mib > 0
                and record.successful_repeats > 0
                and record.all_losses_finite
            ):
                records.append(record)
    if not records:
        raise ValueError("Selected benchmark reports contain no usable completed cases.")
    return {"reports": report_metadata}, records


def recommend_training(
    records: list[BenchmarkRecord],
    *,
    device_name: str,
    compute_capability: tuple[int, int],
    model_parameters: int,
    sequence_length: int,
    architecture_fingerprint: str | None = None,
    precision: str = "fp32",
    model_dtype: str = "float32",
    free_memory_mib: float | None = None,
    total_memory_mib: float | None = None,
) -> TrainingRecommendation:
    """Choose the fastest exact-architecture measured case that leaves memory headroom."""
    if model_parameters <= 0 or sequence_length < 2:
        raise ValueError("Model parameter count and sequence length must be positive.")
    requested_precision = precision.strip().lower()
    reserve = max(512.0, (total_memory_mib or 0.0) * 0.10)
    if model_dtype not in {"float32", "float16", "bfloat16"}:
        raise ValueError(f"Unsupported model dtype for memory estimate: {model_dtype}")
    static_floor = model_parameters * 16 / (1024 ** 2)
    same_hardware = [
        item for item in records
        if item.device_name.casefold() == device_name.casefold()
        and item.compute_capability == compute_capability
    ]
    exact = [
        item for item in same_hardware
        if architecture_fingerprint is not None
        and item.architecture_fingerprint == architecture_fingerprint
        and item.model_parameters == model_parameters
        and item.sequence_length == sequence_length
        and item.precision == requested_precision
        and item.all_losses_finite
        and item.successful_repeats > 0
    ]
    alternatives = sorted(exact, key=lambda item: item.tokens_per_second, reverse=True)
    safe = [
        item for item in alternatives
        if free_memory_mib is not None
        and item.peak_allocated_mib + reserve <= free_memory_mib
    ]
    if safe:
        best = safe[0]
        return TrainingRecommendation(
            evidence="measured", safe_to_launch=True, device_name=device_name,
            compute_capability=compute_capability, model_parameters=model_parameters,
            sequence_length=sequence_length, batch_size=best.batch_size,
            precision=best.precision, activation_checkpointing=best.activation_checkpointing,
            tokens_per_second=best.tokens_per_second, peak_allocated_mib=best.peak_allocated_mib,
            safety_reserve_mib=reserve, static_training_floor_mib=static_floor,
            rationale=(
                f"Selected the fastest exact-architecture measured case with finite loss. "
                f"Observed peak allocation {best.peak_allocated_mib:.0f} MiB plus "
                f"{reserve:.0f} MiB reserve fits within {free_memory_mib:.0f} MiB "
                "currently free. A short runtime preflight is still required."
            ),
            alternatives=tuple({
                "batch_size": item.batch_size,
                "activation_checkpointing": item.activation_checkpointing,
                "tokens_per_second": item.tokens_per_second,
                "peak_allocated_mib": item.peak_allocated_mib,
                "fits_current_free_memory": item in safe,
            } for item in alternatives),
        )
    if exact:
        fastest = alternatives[0]
        reason = (
            f"Exact benchmark cases exist, but none pass the current free-memory "
            f"guard (free={free_memory_mib!r} MiB, reserve={reserve:.0f} MiB). "
            "Do not launch using this recommendation; free GPU memory or benchmark a smaller batch."
        )
        return TrainingRecommendation(
            evidence="measured", safe_to_launch=False, device_name=device_name,
            compute_capability=compute_capability, model_parameters=model_parameters,
            sequence_length=sequence_length, batch_size=fastest.batch_size,
            precision=fastest.precision, activation_checkpointing=fastest.activation_checkpointing,
            tokens_per_second=fastest.tokens_per_second, peak_allocated_mib=fastest.peak_allocated_mib,
            safety_reserve_mib=reserve, static_training_floor_mib=static_floor,
            rationale=reason,
            alternatives=tuple({
                "batch_size": item.batch_size,
                "activation_checkpointing": item.activation_checkpointing,
                "tokens_per_second": item.tokens_per_second,
                "peak_allocated_mib": item.peak_allocated_mib,
                "fits_current_free_memory": False,
            } for item in alternatives),
        )
    if not same_hardware:
        reason = "No benchmark report matches this exact GPU and compute capability."
    elif architecture_fingerprint is None:
        reason = "The selected benchmark report lacks a complete architecture fingerprint."
    else:
        reason = (
            "No exact architecture, model size, context and precision match exists. "
            "Parameter count alone is not sufficient evidence for a safe recommendation."
        )
    return TrainingRecommendation(
        evidence="estimated", safe_to_launch=False, device_name=device_name,
        compute_capability=compute_capability, model_parameters=model_parameters,
        sequence_length=sequence_length, batch_size=None, precision=requested_precision,
        activation_checkpointing=None, tokens_per_second=None, peak_allocated_mib=None,
        safety_reserve_mib=reserve, static_training_floor_mib=static_floor,
        rationale=(reason + f" Static training-state floor is approximately {static_floor:.0f} MiB, "
                   "excluding activations, workspaces and allocator overhead. "
                   "Run a targeted workload benchmark and a runtime preflight."),
    )


def verify_preflight(
    *, peak_allocated_mib: float, free_memory_before_mib: float, total_memory_mib: float,
) -> dict[str, Any]:
    """Classify a completed one-step runtime preflight using measured memory."""
    reserve = max(512.0, total_memory_mib * 0.10)
    fits = peak_allocated_mib + reserve <= free_memory_before_mib
    return {
        "evidence": "preflight_verified" if fits else "preflight_rejected",
        "passed": fits,
        "peak_allocated_mib": round(peak_allocated_mib, 2),
        "free_memory_before_mib": round(free_memory_before_mib, 2),
        "safety_reserve_mib": round(reserve, 2),
        "rationale": (
            "One synthetic forward/backward/optimizer step completed and the measured "
            "peak plus reserve fit the starting free memory."
            if fits else
            "The measured peak plus reserve exceeded starting free memory. Reduce "
            "batch size or context, enable activation checkpointing, or close GPU workloads."
        ),
    }


def recommendation_as_dict(value: TrainingRecommendation) -> dict[str, Any]:
    result = asdict(value)
    result["compute_capability"] = list(value.compute_capability)
    return result
