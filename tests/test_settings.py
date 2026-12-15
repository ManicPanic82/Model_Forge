from PySide6.QtCore import QSettings

from model_forge.core.settings import AppPaths, SettingsStore


def test_settings_round_trip(tmp_path):
    settings_file = tmp_path / "settings.ini"
    qsettings = QSettings(str(settings_file), QSettings.Format.IniFormat)
    store = SettingsStore(qsettings)

    expected = AppPaths(
        workspace=tmp_path / "workspace",
        model_cache=tmp_path / "models",
        dataset_cache=tmp_path / "datasets",
        outputs=tmp_path / "outputs",
    )
    store.save_paths(expected)

    assert store.load_paths() == expected


def test_default_paths_are_distinct_and_not_created():
    paths = AppPaths.defaults()

    assert paths.workspace != paths.model_cache
    assert paths.model_cache != paths.dataset_cache
    assert not paths.workspace.exists()
