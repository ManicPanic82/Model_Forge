"""Lazy runtime capability discovery for optional fine-tuning backends."""

from __future__ import annotations

import importlib.metadata
import platform
import sys
from dataclasses import asdict, dataclass
from typing import Any


_CORE_PACKAGES = ("transformers", "trl", "peft", "accelerate", "datasets")
_OPTIONAL_PACKAGES = ("bitsandbytes", "unsloth")


@dataclass(frozen=True)
class FineTuningDevice:
    """One independently usable CUDA device; VRAM is never aggregated."""

    index: int
    name: str
    total_vram_mib: int | None
    free_vram_mib: int | None
    compute_capability: tuple[int, int] | None
    qlora_compute_eligible: bool
    unsloth_compute_eligible: bool


@dataclass(frozen=True)
class FineTuningCapabilities:
    """Snapshot of installed packages and device-level backend eligibility."""

    operating_system: str
    os_release: str
    python_version: str
    torch_version: str | None
    cuda_version: str | None
    cuda_available: bool
    packages: dict[str, str | None]
    devices: tuple[FineTuningDevice, ...]
    notes: tuple[str, ...]

    @property
    def core_sft_ready(self) -> bool:
        return bool(self.torch_version and self.cuda_available) and all(
            self.packages.get(name) for name in _CORE_PACKAGES
        )

    @property
    def qlora_device_indices(self) -> tuple[int, ...]:
        if not self.core_sft_ready or not self.packages.get("bitsandbytes"):
            return ()
        return tuple(device.index for device in self.devices if device.qlora_compute_eligible)

    @property
    def unsloth_device_indices(self) -> tuple[int, ...]:
        if not self.core_sft_ready or not self.packages.get("unsloth"):
            return ()
        return tuple(device.index for device in self.devices if device.unsloth_compute_eligible)

    def to_dict(self) -> dict[str, Any]:
        return {
            "operating_system": self.operating_system,
            "os_release": self.os_release,
            "python_version": self.python_version,
            "torch_version": self.torch_version,
            "cuda_version": self.cuda_version,
            "cuda_available": self.cuda_available,
            "packages": dict(self.packages),
            "devices": [
                {
                    **asdict(device),
                    "compute_capability": list(device.compute_capability)
                    if device.compute_capability else None,
                }
                for device in self.devices
            ],
            "core_sft_ready": self.core_sft_ready,
            "qlora_device_indices": list(self.qlora_device_indices),
            "unsloth_device_indices": list(self.unsloth_device_indices),
            "notes": list(self.notes),
        }


def _installed_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in (*_CORE_PACKAGES, *_OPTIONAL_PACKAGES):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _load_torch() -> tuple[Any | None, str | None]:
    try:
        import torch
    except Exception as exc:  # Optional runtime must never block the desktop shell.
        return None, f"PyTorch could not be imported: {exc}"
    return torch, None


def probe_finetuning_capabilities(
    *,
    torch_module: Any = None,
    package_versions: dict[str, str | None] | None = None,
    operating_system: str | None = None,
    os_release: str | None = None,
    python_version: str | None = None,
) -> FineTuningCapabilities:
    """Probe installed dependencies and each CUDA device without pooling memory.

    Package presence and compute capability are eligibility checks, not proof
    that a backend can complete a real training step. Callers must label these
    results as detected/eligible until a backend smoke test has passed.
    """
    versions = dict(package_versions) if package_versions is not None else _installed_versions()
    system = operating_system or platform.system()
    release = os_release or platform.release()
    torch_version = None
    cuda_version = None
    cuda_available = False
    devices: list[FineTuningDevice] = []
    notes: list[str] = []

    if torch_module is None:
        torch_module, torch_error = _load_torch()
        if torch_error:
            notes.append(torch_error)

    if torch_module is not None:
        torch_version = str(getattr(torch_module, "__version__", "unknown"))
        torch_runtime = getattr(torch_module, "version", None)
        cuda_version = getattr(torch_runtime, "cuda", None)
        try:
            cuda_available = bool(torch_module.cuda.is_available())
            if cuda_available:
                for index in range(int(torch_module.cuda.device_count())):
                    properties = torch_module.cuda.get_device_properties(index)
                    capability = tuple(
                        int(part) for part in torch_module.cuda.get_device_capability(index)
                    )
                    total_bytes = getattr(properties, "total_memory", None)
                    try:
                        free_bytes, reported_total = torch_module.cuda.mem_get_info(index)
                        total_bytes = reported_total or total_bytes
                    except Exception:
                        free_bytes = None
                    devices.append(
                        FineTuningDevice(
                            index=index,
                            name=str(getattr(properties, "name", f"CUDA device {index}")),
                            total_vram_mib=(
                                int(total_bytes / (1024 * 1024))
                                if total_bytes is not None else None
                            ),
                            free_vram_mib=(
                                int(free_bytes / (1024 * 1024))
                                if free_bytes is not None else None
                            ),
                            compute_capability=capability,
                            qlora_compute_eligible=capability >= (6, 0),
                            unsloth_compute_eligible=capability >= (7, 0),
                        )
                    )
        except Exception as exc:
            cuda_available = False
            devices.clear()
            notes.append(f"CUDA device probe failed: {exc}")

    missing_core = [name for name in _CORE_PACKAGES if not versions.get(name)]
    if missing_core:
        notes.append("Core SFT packages missing: " + ", ".join(missing_core) + ".")
    if not cuda_available:
        notes.append("CUDA is unavailable; GPU fine-tuning cannot be offered.")
    if cuda_available and not versions.get("bitsandbytes"):
        notes.append("bitsandbytes is not installed; QLoRA is unavailable.")
    if cuda_available and not versions.get("unsloth"):
        notes.append("Unsloth is not installed; its accelerated backend is unavailable.")
    if system == "Windows" and release.startswith("10") and versions.get("bitsandbytes"):
        notes.append(
            "Windows 10 bitsandbytes compatibility still requires an end-to-end "
            "quantisation and training smoke test."
        )
    if devices and not any(device.qlora_compute_eligible for device in devices):
        notes.append("No detected CUDA device meets the documented bitsandbytes NF4/FP4 CC 6.0 threshold.")
    if devices and not any(device.unsloth_compute_eligible for device in devices):
        notes.append("No detected CUDA device meets the documented Unsloth CC 7.0 threshold.")

    return FineTuningCapabilities(
        operating_system=system,
        os_release=release,
        python_version=python_version or sys.version.split()[0],
        torch_version=torch_version,
        cuda_version=str(cuda_version) if cuda_version else None,
        cuda_available=cuda_available,
        packages=versions,
        devices=tuple(devices),
        notes=tuple(notes),
    )
