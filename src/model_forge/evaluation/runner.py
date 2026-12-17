"""Run deterministic evaluation cases against a normalized generation adapter."""

from __future__ import annotations

import json
import os
import platform
import tempfile
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable
from importlib.metadata import PackageNotFoundError, version

from model_forge.evaluation.cases import EvaluationDataset
from model_forge.evaluation.metrics import score_json, score_text, score_tool_calls
from model_forge.tools.broker import _redact
from model_forge.tools.calls import parse_tool_calls


Progress = Callable[[int, str], None]


def _timestamp() -> str:
    return datetime.now(UTC).isoformat()


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    ) as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def run_evaluation(
    dataset: EvaluationDataset,
    generator: Any,
    output_root: str | Path,
    *,
    model_label: str,
    config: dict[str, Any] | None = None,
    cancel_event: Any = None,
    progress: Progress | None = None,
) -> dict[str, Any]:
    if not isinstance(model_label, str) or not model_label.strip():
        raise ValueError("Evaluation requires a model label.")
    output_root = Path(output_root).expanduser().resolve()
    run_id = f"evaluation-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}-{uuid.uuid4().hex[:6]}"
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    predictions_path = run_dir / "predictions.jsonl"
    report_path = run_dir / "report.json"
    started_at = _timestamp()
    category_values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    completed = failed = 0
    status = "completed"

    with predictions_path.open("w", encoding="utf-8") as predictions:
        for index, case in enumerate(dataset.cases):
            if cancel_event is not None and cancel_event.is_set():
                status = "cancelled"
                break
            case_record: dict[str, Any] = {
                "case_id": case.case_id,
                "category": case.category,
                "status": "completed",
            }
            try:
                response = generator.generate(case.messages, case.tools or [], cancel_event)
                if cancel_event is not None and cancel_event.is_set():
                    status = "cancelled"
                    case_record["status"] = "cancelled"
                    predictions.write(
                        json.dumps(_redact(case_record), ensure_ascii=False, allow_nan=False) + "\\n"
                    )
                    predictions.flush()
                    break
                if not isinstance(response, dict) or response.get("role") != "assistant":
                    raise ValueError("Generation adapter returned an invalid assistant message.")
                content = response.get("content")
                if content is None:
                    content = ""
                if not isinstance(content, str):
                    raise ValueError("Generation adapter returned non-text content.")
                raw_calls = response.get("tool_calls") or []
                if not isinstance(raw_calls, list):
                    raise ValueError("Generation adapter returned a non-list tool_calls value.")
                calls = parse_tool_calls(raw_calls) if raw_calls else []
                case_record["response"] = content
                case_record["tool_calls"] = [
                    {"name": call.name, "arguments": call.arguments} for call in calls
                ]
                metrics: dict[str, Any] = {}
                if case.expected_text is not None:
                    metrics.update(score_text(content, case.expected_text))
                if case.has_expected_json:
                    metrics.update(score_json(content, case.expected_json))
                if case.expected_tool_calls is not None:
                    metrics.update(
                        score_tool_calls(calls, case.expected_tool_calls, case.tools or [])
                    )
                case_record["metrics"] = metrics
                completed += 1
                for key, value in metrics.items():
                    if isinstance(value, (int, float)):
                        category_values[case.category][key].append(float(value))
            except Exception as exc:
                if cancel_event is not None and cancel_event.is_set():
                    status = "cancelled"
                    case_record["status"] = "cancelled"
                    case_record["error"] = "Evaluation generation was cancelled."
                else:
                    case_record["status"] = "failed"
                    case_record["error"] = f"{type(exc).__name__}: {exc}"
                    failed += 1
            predictions.write(json.dumps(_redact(case_record), ensure_ascii=False, allow_nan=False) + "\n")
            predictions.flush()
            if progress is not None:
                progress(
                    int((index + 1) * 100 / len(dataset.cases)),
                    f"Evaluated {index + 1}/{len(dataset.cases)} cases",
                )

    metrics_summary = {
        category: {
            metric: sum(values) / len(values)
            for metric, values in metrics.items()
            if values
        }
        for category, metrics in category_values.items()
    }
    aggregate_values: dict[str, list[float]] = defaultdict(list)
    for metrics in category_values.values():
        for metric, values in metrics.items():
            aggregate_values[metric].extend(values)
    aggregate = {
        metric: sum(values) / len(values)
        for metric, values in aggregate_values.items()
        if values
    }
    if failed and completed == 0 and status == "completed":
        status = "failed"
    elif failed and completed and status == "completed":
        status = "completed_with_errors"
    report = {
        "schema_version": 1,
        "run_id": run_id,
        "status": status,
        "model_label": model_label,
        "dataset": {
            "source_path": dataset.source_path,
            "source_sha256": dataset.source_sha256,
            "case_count": len(dataset.cases),
        },
        "results": {
            "completed": completed,
            "failed": failed,
            "cancelled": status == "cancelled",
            "aggregate": aggregate,
            "by_category": metrics_summary,
        },
        "config": _redact(config or {}),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "model_forge": _package_version("model-forge"),
        },
        "started_at": started_at,
        "finished_at": _timestamp(),
        "predictions_path": str(predictions_path),
    }
    _write_json_atomic(report_path, report)
    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "predictions_path": str(predictions_path),
        "report_path": str(report_path),
        "report": report,
    }
