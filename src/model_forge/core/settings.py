"""Persistent application paths and preferences."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from PySide6.QtCore import QSettings, QStandardPaths


@dataclass(frozen=True)
class AppPaths:
    workspace: Path
    model_cache: Path
    dataset_cache: Path
    outputs: Path

    @classmethod
    def defaults(cls) -> "AppPaths":
        root_text = QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.AppLocalDataLocation
        )
        root = Path(root_text) if root_text else Path.home() / ".model-forge"
        return cls(
            workspace=root / "workspace",
            model_cache=root / "cache" / "models",
            dataset_cache=root / "cache" / "datasets",
            outputs=root / "outputs",
        )


class SettingsStore:
    """Small QSettings adapter; paths are stored, not created on load."""

    _KEYS: ClassVar[dict[str, str]] = {
        "workspace": "paths/workspace",
        "model_cache": "paths/model_cache",
        "dataset_cache": "paths/dataset_cache",
        "outputs": "paths/outputs",
    }

    def __init__(self, settings: QSettings | None = None) -> None:
        self._settings = settings or QSettings("ManicPanic82", "Model Forge")

    def load_paths(self) -> AppPaths:
        defaults = AppPaths.defaults()
        return AppPaths(
            workspace=Path(self._settings.value(self._KEYS["workspace"], str(defaults.workspace))),
            model_cache=Path(self._settings.value(self._KEYS["model_cache"], str(defaults.model_cache))),
            dataset_cache=Path(self._settings.value(self._KEYS["dataset_cache"], str(defaults.dataset_cache))),
            outputs=Path(self._settings.value(self._KEYS["outputs"], str(defaults.outputs))),
        )

    def save_paths(self, paths: AppPaths) -> None:
        for name, key in self._KEYS.items():
            self._settings.setValue(key, str(getattr(paths, name)))
        self._settings.sync()

    def clear(self) -> None:
        self._settings.clear()
        self._settings.sync()
