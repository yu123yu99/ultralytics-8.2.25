"""Backward-compatible auto-export facade."""

from __future__ import annotations

from typing import Any

from yolov8.core.experimental.auto_exporter import AutoExporter as _ExperimentalAutoExporter


_DEFAULT_FORMAT: Any = object()


class _ExportConfigAdapter:
    def __init__(self, base_config: Any | None, target_format: str | None, overrides: dict[str, Any]) -> None:
        self._base_config = base_config
        self._target_format = target_format
        self._overrides = dict(overrides)

    def get(self, key: str, default: Any = None) -> Any:
        if key in self._overrides:
            return self._overrides[key]

        if key == "model.auto_export":
            return self._read_base(key, True)
        if key == "model.export_format":
            if self._target_format:
                return self._target_format
            return self._read_base(key, "engine")

        return self._read_base(key, default)

    def _read_base(self, key: str, default: Any) -> Any:
        if self._base_config is None or not hasattr(self._base_config, "get"):
            return default
        try:
            value = self._base_config.get(key, default)
        except TypeError:
            value = default
        return default if value in (None, "") else value


class AutoExporter(_ExperimentalAutoExporter):
    """Compatibility wrapper for the historical ``yolov8.core.auto_exporter`` path."""

    def __init__(self, config: Any | None = None) -> None:
        self.config = config

    def export(self, model_path: str, format: str = "onnx", **kwargs: Any) -> str:
        kwargs.setdefault("model.auto_export", True)
        return self.export_if_needed(model_path, format=format, config=self.config, **kwargs)

    @staticmethod
    def export_if_needed(
        model_path: str,
        format: Any = _DEFAULT_FORMAT,
        *,
        config: Any | None = None,
        **kwargs: Any,
    ) -> str:
        if config is None and format is not _DEFAULT_FORMAT and not isinstance(format, str):
            return _ExperimentalAutoExporter.export_if_needed(str(model_path), format)

        target_format = "onnx" if config is None and format is _DEFAULT_FORMAT else None
        if format is not _DEFAULT_FORMAT:
            target_format = str(format)

        export_config = _ExportConfigAdapter(config, target_format, kwargs)
        return _ExperimentalAutoExporter.export_if_needed(str(model_path), export_config)


auto_exporter = AutoExporter()
