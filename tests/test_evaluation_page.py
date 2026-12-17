from model_forge.app.evaluation_page import EvaluationPage
from model_forge.core.jobs import JobManager


def test_evaluation_page_has_local_ollama_defaults_and_controls(qtbot):
    page = EvaluationPage(JobManager())
    qtbot.addWidget(page)

    assert page.endpoint_input.text() == "http://127.0.0.1:11434"
    assert page.model_input.text() == ""
    assert page.max_tokens.value() == 256
    assert page.temperature.value() == 0.0
    assert page.top_p.value() == 1.0
    assert page.timeout.value() == 180
    assert page.run_button.isEnabled()
    assert not page.cancel_button.isEnabled()


def test_evaluation_page_formats_completed_report(qtbot):
    page = EvaluationPage(JobManager())
    qtbot.addWidget(page)
    page._job_id = "job-1"
    page._on_success("job-1", {
        "report": {
            "status": "completed",
            "model_label": "local-test",
            "results": {
                "completed": 2,
                "failed": 0,
                "aggregate": {"exact_match": 1.0, "token_f1": 0.9},
            },
        },
        "report_path": "report.json",
        "predictions_path": "predictions.jsonl",
    })
    assert "local-test" in page.report.toPlainText()
    assert "exact_match: 1.0000" in page.report.toPlainText()
    assert page.run_button.isEnabled()
