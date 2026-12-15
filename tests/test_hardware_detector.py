from model_forge.hardware.detector import (
    GPUDevice,
    HardwareReport,
    _parse_nvidia_smi,
    format_hardware_report,
)


def test_parse_nvidia_smi_output():
    output = (
        "NVIDIA GeForce GTX 1660, 6144, 5296, 7.5, 560.94, GPU-1660\n"
        "NVIDIA GeForce GTX 980, 4096, 3900, 5.2, 560.94, GPU-980\n"
    )

    devices = _parse_nvidia_smi(output)

    assert len(devices) == 2
    assert devices[0].name == "NVIDIA GeForce GTX 1660"
    assert devices[0].total_vram_mib == 6144
    assert devices[0].compute_capability == "7.5"
    assert devices[1].compute_capability == "5.2"


def test_documented_bitsandbytes_compute_capability_gate():
    assert GPUDevice("GTX 1660", compute_capability="7.5").supports_bnb_nf4_by_documented_compute_capability is True
    assert GPUDevice("GTX 980", compute_capability="5.2").supports_bnb_nf4_by_documented_compute_capability is False
    assert GPUDevice("Unknown").supports_bnb_nf4_by_documented_compute_capability is None


def test_report_explains_vram_is_not_pooled():
    report = HardwareReport(
        operating_system="Windows 10",
        processor="Test CPU",
        logical_processors=8,
        ram_total_mib=32768,
        ram_available_mib=16000,
        gpus=(
            GPUDevice("GPU A", 6144, 5000, "7.5"),
            GPUDevice("GPU B", 4096, 3500, "5.2"),
        ),
    )

    rendered = format_hardware_report(report)
    assert "VRAM is not pooled" in rendered
    assert "GPU 0: GPU A" in rendered
    assert "GPU 1: GPU B" in rendered


def test_detect_hardware_uses_nvidia_smi_runner(monkeypatch):
    import subprocess

    from model_forge.hardware import detector

    completed = subprocess.CompletedProcess(
        args=["nvidia-smi"],
        returncode=0,
        stdout="NVIDIA GeForce GTX 1660, 6144, 5000, 7.5, 560.94, GPU-1660\\n",
        stderr="",
    )
    monkeypatch.setattr(
        detector,
        "_probe_torch",
        lambda: ("2.x", "12.6", True, None),
    )

    report = detector.detect_hardware(command_runner=lambda *args, **kwargs: completed)

    assert len(report.gpus) == 1
    assert report.gpus[0].name == "NVIDIA GeForce GTX 1660"
    assert report.torch_cuda_available is True
