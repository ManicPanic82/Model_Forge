"""Hardware-aware mixed-precision helpers for training backends.

FP32 is the safe default. This module never silently upgrades a run to a
lower-precision mode; callers must pass the selected mode explicitly.
"""
from __future__ import annotations

from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PrecisionDecision:
    requested: str
    selected: str
    reason: str
    uses_grad_scaler: bool


def resolve_precision(
    requested: str,
    device: Any,
    *,
    compute_capability: tuple[int, int] | None = None,
    torch_module: Any = None,
) -> PrecisionDecision:
    """Validate a precision choice against the actual device and PyTorch.

    Supported modes are fp32, fp16 and bf16. CUDA FP16 is recommended only
    for CC 7.0+, while CUDA BF16 requires PyTorch's runtime capability probe.
    CPU execution intentionally remains FP32 in this first implementation.
    """
    mode = requested.strip().lower()
    if mode not in {"fp32", "fp16", "bf16"}:
        raise ValueError(f"Unsupported precision mode: {requested!r}.")
    device_type = getattr(device, "type", str(device).split(":", 1)[0])
    if mode == "fp32":
        return PrecisionDecision(mode, "fp32", "FP32 selected explicitly.", False)
    if device_type != "cuda":
        raise ValueError(f"{mode.upper()} training is currently supported only on CUDA.")
    if torch_module is None:
        import torch as torch_module
    if not torch_module.cuda.is_available():
        raise RuntimeError("CUDA precision was requested but CUDA is unavailable.")
    if mode == "fp16":
        if compute_capability is None:
            index = getattr(device, "index", None)
            index = 0 if index is None else index
            major, minor = torch_module.cuda.get_device_capability(index)
            compute_capability = (major, minor)
        if compute_capability < (7, 0):
            raise ValueError(
                "CUDA FP16 training requires compute capability 7.0 or newer "
                "for this backend. Select FP32 on this device."
            )
        return PrecisionDecision(
            mode, "fp16", f"CUDA compute capability {compute_capability[0]}.{compute_capability[1]} supports the FP16 path.",
            True,
        )
    # PyTorch's BF16 capability probe uses the current CUDA device. Keep it
    # aligned with the explicitly selected device rather than cuda:0 by default.
    with torch_module.cuda.device(device):
        supported = bool(torch_module.cuda.is_bf16_supported())
    if not supported:
        raise ValueError("This CUDA device/runtime does not report BF16 support.")
    return PrecisionDecision(mode, "bf16", "PyTorch reports CUDA BF16 support.", False)


def autocast_context(decision: PrecisionDecision, device: Any, *, torch_module: Any = None):
    """Return an autocast context for a previously validated decision."""
    if decision.selected == "fp32":
        return nullcontext()
    if torch_module is None:
        import torch as torch_module
    dtype = torch_module.float16 if decision.selected == "fp16" else torch_module.bfloat16
    stack = ExitStack()
    stack.enter_context(torch_module.cuda.device(device))
    stack.enter_context(torch_module.autocast(device_type="cuda", dtype=dtype))
    return stack


def create_grad_scaler(
    decision: PrecisionDecision, device: Any = "cuda", *, torch_module: Any = None
):
    """Create a GradScaler only for CUDA FP16, where it is required."""
    if not decision.uses_grad_scaler:
        return None
    if torch_module is None:
        import torch as torch_module
    # GradScaler is associated with the current CUDA device on older PyTorch
    # APIs, so create it while the requested device is active.
    with torch_module.cuda.device(device):
        amp = getattr(torch_module, "amp", None)
        if amp is not None and hasattr(amp, "GradScaler"):
            try:
                return amp.GradScaler("cuda")
            except TypeError:
                return amp.GradScaler()
        return torch_module.cuda.amp.GradScaler()
