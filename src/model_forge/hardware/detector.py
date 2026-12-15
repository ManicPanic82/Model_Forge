"""Best-effort, dependency-light local hardware discovery."""

from __future__ import annotations

import csv
import io
import os
import platform
import subprocess
from dataclasses import dataclass, field
from typing import Sequence


@dataclass(frozen=True)
class GPUDevice:
    name: str
    total_vram_mib: int | None = None
    free_vram_mib: int | None = None
    compute_capability: str | None = None
    driver_version: str | None = None
    uuid: str | None = None
    torch_device_name: str | None = None

    @property
    def supports_bnb_nf4_by_documented_compute_capability(self) -> bool | None:
        """Return the documented CC 6.0+ capability check, not an install guarantee."""
        if not self.compute_capability:
            return None
        try:
            major, minor = self.compute_capability.split(".", maxsplit=1)
            return (int(major), int(minor)) >= (6, 0)
        except (TypeError, ValueError):
            return None


@dataclass(frozen=True)
class HardwareReport:
    operating_system: str
    processor: str
    logical_processors: int
    ram_total_mib: int | None
    ram_available_mib: int | None
    gpus: tuple[GPUDevice, ...] = ()
    torch_version: str | None = None
    torch_cuda_version: str | None = None
    torch_cuda_available: bool | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)


def _parse_nvidia_smi(output: str) -> tuple[GPUDevice, ...]:
    devices: list[GPUDevice] = []
    for row in csv.reader(io.StringIO(output), skipinitialspace=True):
        values = [value.strip() for value in row]
        if len(values) < 6 or not values[0]:
            continue
        try:
            total = int(float(values[1])) if values[1] else None
            free = int(float(values[2])) if values[2] else None
        except ValueError:
            total, free = None, None
        devices.append(
            GPUDevice(
                name=values[0],
                total_vram_mib=total,
                free_vram_mib=free,
                compute_capability=values[3] or None,
                driver_version=values[4] or None,
                uuid=values[5] or None,
            )
        )
    return tuple(devices)


def _read_ram() -> tuple[int | None, int | None]:
    if platform.system() == "Windows":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return (
                    status.ullTotalPhys // (1024 * 1024),
                    status.ullAvailPhys // (1024 * 1024),
                )
        except (AttributeError, OSError):
            pass
    else:
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            total = os.sysconf("SC_PHYS_PAGES") * page_size
            available = os.sysconf("SC_AVPHYS_PAGES") * page_size
            return total // (1024 * 1024), available // (1024 * 1024)
        except (AttributeError, OSError, ValueError):
            pass
    return None, None


def _probe_torch() -> tuple[str | None, str | None, bool | None, dict[int, str], str | None]:
    try:
        import torch
    except Exception as exc:  # Optional backend must never prevent app startup.
        return None, None, None, {}, f"PyTorch is not available: {exc}"

    try:
        available = bool(torch.cuda.is_available())
        names: dict[int, str] = {}
        if available:
            for index in range(torch.cuda.device_count()):
                names[index] = torch.cuda.get_device_name(index)
        return torch.__version__, torch.version.cuda, available, names, None
    except Exception as exc:
        return torch.__version__, torch.version.cuda, False, {}, f"PyTorch CUDA probe failed: {exc}"


def detect_hardware(
    *,
    nvidia_smi_path: str = "nvidia-smi",
    command_runner=subprocess.run,
) -> HardwareReport:
    """Collect hardware facts without requiring PyTorch or NVIDIA tooling."""
    notes: list[str] = []
    gpus: tuple[GPUDevice, ...] = ()

    try:
        result = command_runner(
            [
                nvidia_smi_path,
                "--query-gpu=name,memory.total,memory.free,compute_cap,driver_version,uuid",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        if result.returncode == 0:
            gpus = _parse_nvidia_smi(result.stdout)
        else:
            notes.append((result.stderr or "nvidia-smi returned an error").strip())
    except (FileNotFoundError, OSError, subprocess.SubprocessError) as exc:
        notes.append(f"NVIDIA management utility unavailable: {exc}")

    torch_version, torch_cuda, torch_available, torch_names, torch_note = _probe_torch()
    if torch_note:
        notes.append(torch_note)

    if gpus and torch_names:
        gpus = tuple(
            GPUDevice(
                name=gpu.name,
                total_vram_mib=gpu.total_vram_mib,
                free_vram_mib=gpu.free_vram_mib,
                compute_capability=gpu.compute_capability,
                driver_version=gpu.driver_version,
                uuid=gpu.uuid,
                torch_device_name=torch_names.get(index),
            )
            for index, gpu in enumerate(gpus)
        )

    total_ram, available_ram = _read_ram()
    return HardwareReport(
        operating_system=f"{platform.system()} {platform.release()}",
        processor=platform.processor() or platform.machine(),
        logical_processors=os.cpu_count() or 1,
        ram_total_mib=total_ram,
        ram_available_mib=available_ram,
        gpus=gpus,
        torch_version=torch_version,
        torch_cuda_version=torch_cuda,
        torch_cuda_available=torch_available,
        notes=tuple(notes),
    )


def format_hardware_report(report: HardwareReport) -> str:
    """Render a readable diagnostic summary for the desktop UI and logs."""
    lines = [
        f"Operating system: {report.operating_system}",
        f"Processor: {report.processor}",
        f"Logical processors: {report.logical_processors}",
        "RAM: "
        + (
            f"{report.ram_available_mib:,} MiB available / {report.ram_total_mib:,} MiB total"
            if report.ram_total_mib is not None and report.ram_available_mib is not None
            else "Unavailable"
        ),
        f"PyTorch: {report.torch_version or 'Not installed'}",
        f"PyTorch CUDA runtime: {report.torch_cuda_version or 'Unavailable'}",
        f"PyTorch CUDA available: {report.torch_cuda_available if report.torch_cuda_available is not None else 'Unknown'}",
        "",
        "Graphics devices:",
    ]
    if not report.gpus:
        lines.append("  No NVIDIA GPU information detected.")
    for index, gpu in enumerate(report.gpus):
        memory = (
            f"{gpu.free_vram_mib:,} / {gpu.total_vram_mib:,} MiB free"
            if gpu.total_vram_mib is not None and gpu.free_vram_mib is not None
            else "VRAM unavailable"
        )
        lines.append(f"  GPU {index}: {gpu.name} ({memory})")
        lines.append(f"    Compute capability: {gpu.compute_capability or 'Unknown'}")
        lines.append(f"    Driver: {gpu.driver_version or 'Unknown'}")
        if gpu.supports_bnb_nf4_by_documented_compute_capability is not None:
            lines.append(
                "    bitsandbytes NF4/FP4 compute-capability check: "
                + ("meets documented CC threshold" if gpu.supports_bnb_nf4_by_documented_compute_capability else "below documented CC threshold")
            )
    if report.notes:
        lines.extend(["", "Notes:", *(f"  - {note}" for note in report.notes)])
    lines.extend(["", "GPU memory is reported per device. VRAM is not pooled across cards."])
    return "\n".join(lines)
