import pytest
from contextlib import nullcontext

from model_forge.training.precision import (
    PrecisionDecision,
    autocast_context,
    create_grad_scaler,
    resolve_precision,
)


class FakeCuda:
    def __init__(self, available=True, bf16=False, capability=(7, 5)):
        self.available = available
        self.bf16 = bf16
        self.capability = capability

    def device(self, device):
        return nullcontext()

    def is_available(self):
        return self.available

    def is_bf16_supported(self):
        return self.bf16

    def get_device_capability(self, index):
        return self.capability


class FakeTorch:
    float16 = "float16"
    bfloat16 = "bfloat16"

    def __init__(self, cuda):
        self.cuda = cuda


def test_fp32_is_safe_default_without_cuda_probe():
    result = resolve_precision("fp32", "cpu", torch_module=None)
    assert result == PrecisionDecision("fp32", "fp32", "FP32 selected explicitly.", False)


def test_fp16_requires_supported_cuda_capability():
    torch = FakeTorch(FakeCuda(capability=(7, 5)))
    result = resolve_precision("fp16", "cuda:0", torch_module=torch)
    assert result.selected == "fp16"
    assert result.uses_grad_scaler
    with pytest.raises(ValueError, match="7.0 or newer"):
        resolve_precision("fp16", "cuda:0", compute_capability=(5, 2), torch_module=torch)


def test_bf16_requires_runtime_support():
    unsupported = FakeTorch(FakeCuda(bf16=False))
    with pytest.raises(ValueError, match="BF16 support"):
        resolve_precision("bf16", "cuda:0", torch_module=unsupported)
    supported = FakeTorch(FakeCuda(bf16=True))
    assert resolve_precision("bf16", "cuda:0", torch_module=supported).selected == "bf16"


def test_low_precision_rejected_on_cpu_and_unknown_modes():
    with pytest.raises(ValueError, match="only on CUDA"):
        resolve_precision("fp16", "cpu")
    with pytest.raises(ValueError, match="Unsupported precision"):
        resolve_precision("fp8", "cuda")


def test_fp32_autocast_context_is_noop():
    decision = PrecisionDecision("fp32", "fp32", "test", False)
    with autocast_context(decision, "cpu"):
        assert True


def test_scaler_only_requested_for_fp16():
    assert create_grad_scaler(PrecisionDecision("fp32", "fp32", "test", False)) is None
    assert create_grad_scaler(PrecisionDecision("bf16", "bf16", "test", False)) is None


def test_cuda_autocast_enters_selected_device_context():
    from contextlib import nullcontext
    calls = []
    class FakeCuda:
        def device(self, device):
            calls.append(("device", str(device)))
            return nullcontext()

    class FakeTorch:
        float16 = "float16"
        bfloat16 = "bfloat16"
        cuda = FakeCuda()

        @staticmethod
        def autocast(**kwargs):
            calls.append(("autocast", kwargs))
            return nullcontext()

    decision = PrecisionDecision("fp16", "fp16", "test", True)
    with autocast_context(decision, "cuda:1", torch_module=FakeTorch):
        pass
    assert calls[0] == ("device", "cuda:1")
    assert calls[1] == ("autocast", {"device_type": "cuda", "dtype": "float16"})



def test_grad_scaler_is_created_on_selected_cuda_device():
    from contextlib import nullcontext

    calls = []

    class FakeCuda:
        def device(self, device):
            calls.append(("device", str(device)))
            return nullcontext()

    class FakeGradScaler:
        def __init__(self, device):
            calls.append(("scaler", device))

    class FakeAmp:
        GradScaler = FakeGradScaler

    class FakeTorch:
        cuda = FakeCuda()
        amp = FakeAmp()

    decision = PrecisionDecision("fp16", "fp16", "test", True)
    scaler = create_grad_scaler(decision, "cuda:1", torch_module=FakeTorch)
    assert isinstance(scaler, FakeGradScaler)
    assert calls == [("device", "cuda:1"), ("scaler", "cuda")]



def test_bf16_capability_probe_uses_selected_cuda_device():
    from contextlib import nullcontext

    calls = []

    class FakeCuda:
        def device(self, device):
            calls.append(("device", str(device)))
            return nullcontext()

        def is_available(self):
            return True

        def is_bf16_supported(self):
            calls.append(("bf16_probe", None))
            return True

    class FakeTorch:
        cuda = FakeCuda()

    decision = resolve_precision("bf16", "cuda:1", torch_module=FakeTorch)
    assert decision.selected == "bf16"
    assert calls == [("device", "cuda:1"), ("bf16_probe", None)]
