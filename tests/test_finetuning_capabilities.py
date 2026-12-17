from types import SimpleNamespace

from model_forge.finetuning.capabilities import probe_finetuning_capabilities


class FakeCuda:
    def is_available(self):
        return True

    def device_count(self):
        return 2

    def get_device_properties(self, index):
        names = ("GTX 1660", "GTX 980")
        return SimpleNamespace(name=names[index], total_memory=(6 if index == 0 else 4) * 1024**3)

    def get_device_capability(self, index):
        return ((7, 5), (5, 2))[index]

    def mem_get_info(self, index):
        total = (6 if index == 0 else 4) * 1024**3
        return total // 2, total


class FakeTorch:
    __version__ = "2.14.1+cu126"
    version = SimpleNamespace(cuda="12.6")
    cuda = FakeCuda()


def test_finetuning_capabilities_are_per_gpu_and_do_not_pool_vram():
    packages = {
        "transformers": "5.27.1",
        "trl": "1.20.0",
        "peft": "0.21.3",
        "accelerate": "1.16.0",
        "datasets": "4.7.0",
        "datasets": "4.7.0",
        "bitsandbytes": "0.51.0",
        "unsloth": "2026.12",
    }
    report = probe_finetuning_capabilities(
        torch_module=FakeTorch(),
        package_versions=packages,
        operating_system="Windows",
        os_release="10",
    )

    assert report.core_sft_ready
    assert [device.name for device in report.devices] == ["GTX 1660", "GTX 980"]
    assert [device.total_vram_mib for device in report.devices] == [6144, 4096]
    assert report.qlora_device_indices == (0,)
    assert report.unsloth_device_indices == (0,)
    assert any("Windows 10" in note for note in report.notes)
    assert report.to_dict()["qlora_device_indices"] == [0]


def test_finetuning_capabilities_report_missing_optional_backend():
    packages = {
        "transformers": "5.27.1",
        "trl": "1.20.0",
        "peft": "0.21.3",
        "accelerate": "1.16.0",
        "datasets": "4.7.0",
        "bitsandbytes": None,
        "unsloth": None,
    }
    report = probe_finetuning_capabilities(
        torch_module=FakeTorch(),
        package_versions=packages,
    )

    assert report.core_sft_ready
    assert report.qlora_device_indices == ()
    assert report.unsloth_device_indices == ()
    assert any("bitsandbytes is not installed" in note for note in report.notes)


def test_finetuning_capabilities_without_cuda_never_claim_gpu_backend_ready(monkeypatch):
    class CpuCuda:
        def is_available(self):
            return False

        def device_count(self):
            return 0

    cpu_torch = SimpleNamespace(
        __version__="2.14.1+cpu",
        version=SimpleNamespace(cuda=None),
        cuda=CpuCuda(),
    )
    packages = {
        "transformers": "5.27.1",
        "trl": "1.20.0",
        "peft": "0.21.3",
        "accelerate": "1.16.0",
        "datasets": "4.7.0",
        "bitsandbytes": "0.51.0",
        "unsloth": "2026.12",
    }
    report = probe_finetuning_capabilities(
        torch_module=cpu_torch,
        package_versions=packages,
    )

    assert not report.cuda_available
    assert not report.core_sft_ready
    assert report.qlora_device_indices == ()
    assert report.unsloth_device_indices == ()
