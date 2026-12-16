from model_forge.training.gpu_monitor import parse_nvidia_smi_csv


def test_parse_nvidia_smi_csv_preserves_uuid_and_metrics():
    rows = parse_nvidia_smi_csv(
        "GPU-abc, 37, 62, 81.25, 2048, 6144\n"
        "GPU-def, 4, 40, 12.00, 512, 4096\n"
    )
    assert rows == [
        {
            "uuid": "GPU-abc",
            "utilization_percent": 37.0,
            "temperature_c": 62.0,
            "power_w": 81.25,
            "memory_used_mib": 2048.0,
            "memory_total_mib": 6144.0,
        },
        {
            "uuid": "GPU-def",
            "utilization_percent": 4.0,
            "temperature_c": 40.0,
            "power_w": 12.0,
            "memory_used_mib": 512.0,
            "memory_total_mib": 4096.0,
        },
    ]


def test_parse_nvidia_smi_csv_handles_unsupported_fields_and_bad_rows():
    rows = parse_nvidia_smi_csv(
        "GPU-abc, N/A, 55, [N/A], 1024, 6144\n"
        "not,a,complete,row\n"
    )
    assert len(rows) == 1
    assert rows[0]["utilization_percent"] is None
    assert rows[0]["temperature_c"] == 55.0
    assert rows[0]["power_w"] is None
