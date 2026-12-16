"""Low-overhead, optional NVIDIA telemetry sampled outside the training loop.

The monitor reports every visible NVIDIA GPU by UUID. It deliberately does
not assume CUDA device indices match nvidia-smi indices (CUDA_VISIBLE_DEVICES
can reorder devices), and it never makes telemetry a training prerequisite.
"""
from __future__ import annotations

import csv
import io
import shutil
import subprocess
import threading
from typing import Any


_QUERY = (
    "uuid,utilization.gpu,temperature.gpu,power.draw,memory.used,memory.total"
)


def _number(value: str) -> float | None:
    value = value.strip()
    if not value or value.upper() in {"N/A", "[N/A]", "NOT SUPPORTED"}:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def parse_nvidia_smi_csv(output: str) -> list[dict[str, Any]]:
    """Parse nvidia-smi CSV without assuming a GPU ordering."""
    devices: list[dict[str, Any]] = []
    for row in csv.reader(io.StringIO(output), skipinitialspace=True):
        if len(row) < 6:
            continue
        uuid = row[0].strip()
        if not uuid:
            continue
        devices.append({
            "uuid": uuid,
            "utilization_percent": _number(row[1]),
            "temperature_c": _number(row[2]),
            "power_w": _number(row[3]),
            "memory_used_mib": _number(row[4]),
            "memory_total_mib": _number(row[5]),
        })
    return devices


class NvidiaSmiMonitor:
    """Poll all visible NVIDIA devices on a daemon thread, never per step."""

    def __init__(self, interval_seconds: float = 1.0) -> None:
        self.interval_seconds = max(0.5, float(interval_seconds))
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._latest: list[dict[str, Any]] = []
        self._available = shutil.which("nvidia-smi") is not None

    @property
    def available(self) -> bool:
        return self._available

    def start(self) -> None:
        if not self._available or (self._thread and self._thread.is_alive()):
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="model-forge-gpu-monitor", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        f"--query-gpu={_QUERY}",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                    check=False,
                )
                if result.returncode == 0:
                    snapshot = parse_nvidia_smi_csv(result.stdout)
                    with self._lock:
                        self._latest = snapshot
            except (OSError, subprocess.SubprocessError):
                pass
            self._stop.wait(self.interval_seconds)

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(device) for device in self._latest]

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.5)
