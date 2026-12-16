import json

import pytest

from model_forge.training.advisor import (
    load_benchmark_records,
    recommend_training,
    verify_preflight,
)


def report(tmp_path):
    payload = {
        "device": "NVIDIA GeForce GTX 1660",
        "compute_capability": [7, 5],
        "cases": [
            {
                "status": "completed", "parameters": 50_000_000,
                "sequence_length": 4096, "batch_size": 2, "precision": "fp32",
                "activation_checkpointing": False,
                "median_tokens_per_second": 2481.46,
                "median_peak_allocated_mib": 5942.07,
                "successful_repeats": 3, "all_losses_finite": True,
                "repetitions": [
                    {"status": "completed", "peak_allocated_mib": 5900.0},
                    {"status": "completed", "peak_allocated_mib": 5942.07},
                    {"status": "completed", "peak_allocated_mib": 6000.0},
                ],
            },
            {
                "status": "completed", "parameters": 50_000_000,
                "sequence_length": 4096, "batch_size": 2, "precision": "fp32",
                "activation_checkpointing": True,
                "median_tokens_per_second": 3408.08,
                "median_peak_allocated_mib": 1871.19,
                "successful_repeats": 3, "all_losses_finite": True,
                "repetitions": [
                    {"status": "completed", "peak_allocated_mib": 1800.0},
                    {"status": "completed", "peak_allocated_mib": 1871.19},
                    {"status": "completed", "peak_allocated_mib": 1900.0},
                ],
            },
        ],
    }
    path = tmp_path / "matrix.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_loads_completed_benchmark_cases(tmp_path):
    metadata, records = load_benchmark_records(report(tmp_path))
    assert metadata["reports"][0]["device"].endswith("1660")
    assert len(records) == 2
    assert records[1].activation_checkpointing is True


def test_recommends_fastest_safe_exact_match(tmp_path):
    _, records = load_benchmark_records(report(tmp_path))
    result = recommend_training(
        records,
        device_name="NVIDIA GeForce GTX 1660",
        compute_capability=(7, 5),
        model_parameters=50_000_000,
        sequence_length=4096,
        precision="fp32",
        free_memory_mib=5500,
        total_memory_mib=6144,
    )
    assert result.evidence == "measured"
    assert result.safe_to_launch
    assert result.activation_checkpointing is True
    assert result.tokens_per_second == pytest.approx(3408.08)
    assert result.peak_allocated_mib == pytest.approx(1900.0)


def test_rejects_exact_benchmark_that_exceeds_current_free_memory(tmp_path):
    _, records = load_benchmark_records(report(tmp_path))
    result = recommend_training(
        records,
        device_name="NVIDIA GeForce GTX 1660",
        compute_capability=(7, 5),
        model_parameters=50_000_000,
        sequence_length=4096,
        precision="fp32",
        free_memory_mib=2200,
        total_memory_mib=6144,
    )
    assert result.evidence == "measured"
    assert not result.safe_to_launch


def test_unknown_configuration_is_estimated_not_verified(tmp_path):
    _, records = load_benchmark_records(report(tmp_path))
    result = recommend_training(
        records,
        device_name="NVIDIA GeForce GTX 1660",
        compute_capability=(7, 5),
        model_parameters=50_000_000,
        sequence_length=2048,
        precision="fp32",
        free_memory_mib=5500,
        total_memory_mib=6144,
    )
    assert result.evidence == "estimated"
    assert not result.safe_to_launch
    assert result.batch_size is None


def test_preflight_reports_memory_guard():
    result = verify_preflight(
        peak_allocated_mib=1800, free_memory_before_mib=5000, total_memory_mib=6144
    )
    assert result["passed"]
    assert result["evidence"] == "preflight_verified"


def test_combines_multiple_benchmark_reports(tmp_path):
    source = report(tmp_path)
    _, records = load_benchmark_records([source, source])
    assert len(records) == 4
