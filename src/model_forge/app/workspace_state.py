"""Lightweight shared references to the current Model Forge workspace artifacts."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QSettings, Signal


class WorkspaceState(QObject):
    """App-level artifact registry; stores paths, never large artifact contents."""

    changed = Signal()

    _KEYS = (
        "dataset_path", "train_split_path", "validation_split_path", "test_split_path",
        "tokenizer_path", "tokenizer_manifest_path", "config_path",
        "train_token_stream_path", "validation_token_stream_path", "test_token_stream_path",
        "last_run_path", "fine_tuning_run_path", "adapter_path", "fine_tuning_manifest_path",
    )

    def __init__(self, settings: QSettings | None = None) -> None:
        super().__init__()
        self._settings = (
            settings if settings is not None else QSettings("ManicPanic82", "Model Forge")
        )
        self._settings.beginGroup("workspace")
        for key in self._KEYS:
            setattr(self, key, self._settings.value(key, "", type=str))
        self._settings.endGroup()

    @staticmethod
    def _path(value: Any) -> str:
        if value is None or str(value).strip() == "":
            return ""
        return str(Path(value).expanduser().resolve())

    def _set(self, **values: Any) -> None:
        changed = False
        self._settings.beginGroup("workspace")
        for key, value in values.items():
            if key not in self._KEYS:
                continue
            path = self._path(value)
            if getattr(self, key) != path:
                setattr(self, key, path)
                self._settings.setValue(key, path)
                changed = True
        self._settings.endGroup()
        self._settings.sync()
        if changed:
            self.changed.emit()

    def set_dataset_import(self, records_path: Any) -> None:
        self._set(
            dataset_path=records_path,
            train_split_path="", validation_split_path="", test_split_path="",
            tokenizer_path="", tokenizer_manifest_path="", config_path="",
            train_token_stream_path="", validation_token_stream_path="", test_token_stream_path="",
            last_run_path="",
            fine_tuning_run_path="", adapter_path="", fine_tuning_manifest_path="",
        )

    def set_prepared_dataset(self, result: dict[str, Any]) -> None:
        paths = result.get("split_paths", {})
        manifest_path = self._path(result.get("manifest_path", ""))
        dataset_changed = bool(self.dataset_path and self.dataset_path != manifest_path)
        invalidated = {
            "train_token_stream_path": "", "validation_token_stream_path": "",
            "test_token_stream_path": "", "last_run_path": "",
        }
        if dataset_changed:
            invalidated.update(
                tokenizer_path="", tokenizer_manifest_path="", config_path="",
                fine_tuning_run_path="", adapter_path="", fine_tuning_manifest_path="",
            )
        self._set(
            dataset_path=manifest_path,
            train_split_path=paths.get("train", ""),
            validation_split_path=paths.get("validation", ""),
            test_split_path=paths.get("test", ""),
            **invalidated,
        )

    def set_tokenizer(self, tokenizer_path: Any, manifest_path: Any) -> None:
        self._set(
            tokenizer_path=tokenizer_path, tokenizer_manifest_path=manifest_path,
            config_path="", train_token_stream_path="", validation_token_stream_path="",
            test_token_stream_path="", last_run_path="",
        )

    def set_config(self, config_path: Any) -> None:
        self._set(config_path=config_path, last_run_path="")

    def set_token_stream(self, source_path: Any, result: dict[str, Any]) -> None:
        source = self._path(source_path)
        if source and source == self._path(self.validation_split_path):
            key = "validation_token_stream_path"
        elif source and source == self._path(self.test_split_path):
            key = "test_token_stream_path"
        elif source and source == self._path(self.train_split_path):
            key = "train_token_stream_path"
        else:
            source_name = Path(str(source_path)).stem.lower()
            key = "validation_token_stream_path" if "validation" in source_name or "valid" in source_name else (
                "test_token_stream_path" if "test" in source_name else "train_token_stream_path"
            )
        self._set(**{key: result.get("token_stream", "")}, last_run_path="")

    def set_last_run(self, run_path: Any) -> None:
        self._set(last_run_path=run_path)

    def set_finetuning_run(self, result: dict[str, Any]) -> None:
        self._set(
            fine_tuning_run_path=result.get("run_dir", ""),
            adapter_path=result.get("adapter_dir", ""),
            fine_tuning_manifest_path=result.get("manifest_path", ""),
        )

    def has(self, key: str) -> bool:
        value = getattr(self, key, "")
        return bool(value) and Path(value).exists()
