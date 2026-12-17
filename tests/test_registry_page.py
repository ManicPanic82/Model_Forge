from model_forge.app.registry_page import RegistryPage
from model_forge.core.jobs import JobManager
from model_forge.core.registry import ArtifactRegistry


def test_registry_page_lists_artifacts_and_displays_lineage(qtbot, tmp_path):
    artifact_path = tmp_path / "adapter"
    artifact_path.mkdir()
    (artifact_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    registry = ArtifactRegistry(tmp_path / "registry.sqlite3")
    base_path = tmp_path / "base"
    base_path.mkdir()
    (base_path / "config.json").write_text("{}", encoding="utf-8")
    base = registry.register_artifact("Base", "base_model", base_path)
    adapter = registry.register_artifact(
        "Adapter", "adapter", artifact_path, parent_id=base.artifact_id
    )

    page = RegistryPage(JobManager(), registry=registry)
    qtbot.addWidget(page)

    assert page.table.rowCount() == 2
    row = next(
        index for index in range(page.table.rowCount())
        if page.table.item(index, 0).text() == "Adapter"
    )
    page.table.selectRow(row)
    assert adapter.sha256 in page.details.toPlainText()
    assert "Base" in page.details.toPlainText()


def test_registry_page_does_not_create_workspace_on_open(qtbot, monkeypatch, tmp_path):
    from model_forge.core.settings import AppPaths, SettingsStore

    paths = AppPaths(
        workspace=tmp_path / "workspace",
        model_cache=tmp_path / "model-cache",
        dataset_cache=tmp_path / "dataset-cache",
        outputs=tmp_path / "outputs",
    )
    monkeypatch.setattr(SettingsStore, "load_paths", lambda self: paths)

    page = RegistryPage(JobManager())
    qtbot.addWidget(page)

    assert not paths.workspace.exists()
