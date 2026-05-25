from __future__ import annotations

import importlib

from yolov8.core.auto_exporter import AutoExporter

facade_module = importlib.import_module("yolov8.core.auto_exporter")


class _Config:
    def __init__(self, values):
        self._values = values

    def get(self, key, default=None):
        return self._values.get(key, default)


def test_package_auto_exporter_import_uses_facade():
    from yolov8.core import auto_exporter

    assert auto_exporter.AutoExporter is AutoExporter


def test_legacy_auto_exporter_delegates_to_real_exporter(monkeypatch):
    calls = {}

    def fake_export_if_needed(model_path, config):
        calls["model_path"] = model_path
        calls["auto_export"] = config.get("model.auto_export")
        calls["format"] = config.get("model.export_format")
        calls["imgsz"] = config.get("prediction.imgsz")
        return "model.onnx"

    monkeypatch.setattr(
        facade_module._ExperimentalAutoExporter,
        "export_if_needed",
        staticmethod(fake_export_if_needed),
    )

    result = AutoExporter.export_if_needed("model.pt", format="onnx", **{"prediction.imgsz": 320})

    assert result == "model.onnx"
    assert calls == {
        "model_path": "model.pt",
        "auto_export": True,
        "format": "onnx",
        "imgsz": 320,
    }


def test_explicit_export_forces_auto_export_even_when_config_disables_it(monkeypatch):
    calls = {}

    def fake_export_if_needed(model_path, config):
        calls["auto_export"] = config.get("model.auto_export")
        calls["format"] = config.get("model.export_format")
        return f"{model_path}.engine"

    monkeypatch.setattr(
        facade_module._ExperimentalAutoExporter,
        "export_if_needed",
        staticmethod(fake_export_if_needed),
    )

    exporter = AutoExporter(_Config({"model.auto_export": False, "model.export_format": "onnx"}))
    result = exporter.export("model.pt", format="engine")

    assert result == "model.pt.engine"
    assert calls == {"auto_export": True, "format": "engine"}
