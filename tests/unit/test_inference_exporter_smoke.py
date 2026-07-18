from datetime import datetime
import json
from pathlib import Path

import pytest

from yolov8.gui.core import inference_exporter as exporter_module


class _FixedDatetime(datetime):
    @classmethod
    def now(cls):
        return cls(2026, 7, 8, 15, 30, 45)


class _PathHelper:
    def __init__(self, report_dir: Path) -> None:
        self.report_dir = report_dir

    def get_report_dir(self, create=False):
        if create:
            self.report_dir.mkdir(parents=True, exist_ok=True)
        return self.report_dir


def _patch_exporter_defaults(monkeypatch):
    values = {
        "inference_exporter.file_prefix": "session_",
        "inference_exporter.session_timestamp_format": "%Y-%m-%d_%H-%M",
        "inference_exporter.csv_extension": ".csv",
        "inference_exporter.json_extension": ".json",
    }
    monkeypatch.setattr(
        exporter_module,
        "get_gui_default",
        lambda key: values[key],
        raising=False,
    )


def test_inference_exporter_session_timestamp_uses_configured_format(monkeypatch):
    _patch_exporter_defaults(monkeypatch)
    monkeypatch.setattr(exporter_module, "datetime", _FixedDatetime)

    exporter = exporter_module.InferenceExporter()
    assert exporter._session_start == "2026-07-08_15-30"

    exporter._session_start = "old"
    exporter.clear()
    assert exporter._session_start == "2026-07-08_15-30"


def test_inference_exporter_default_path_uses_configured_prefix(monkeypatch, tmp_path):
    _patch_exporter_defaults(monkeypatch)
    monkeypatch.setattr(
        exporter_module,
        "get_path_helper",
        lambda: _PathHelper(tmp_path / "reports"),
    )
    exporter = exporter_module.InferenceExporter()
    exporter._session_start = "SESSION"

    assert exporter._default_path("csv") == tmp_path / "reports" / "session_SESSION.csv"
    assert exporter._default_path("json") == tmp_path / "reports" / "session_SESSION.json"


def test_inference_exporter_appends_default_suffix_for_explicit_paths(monkeypatch, tmp_path):
    _patch_exporter_defaults(monkeypatch)
    exporter = exporter_module.InferenceExporter()
    exporter.record({"timestamp": "2026-07-08T15:30:45", "fps": 12.345, "count": 2})

    csv_path = exporter.save_csv(tmp_path / "manual_csv")
    json_path = exporter.save_json(tmp_path / "manual_json")

    assert csv_path == tmp_path / "manual_csv.csv"
    assert csv_path.exists()
    assert json_path == tmp_path / "manual_json.json"
    assert json.loads(json_path.read_text(encoding="utf-8"))["frames"] == 1


def test_inference_exporter_rejects_empty_exports(monkeypatch, tmp_path):
    _patch_exporter_defaults(monkeypatch)
    exporter = exporter_module.InferenceExporter()

    assert exporter.record_count == 0
    with pytest.raises(ValueError, match="没有可导出的推理记录"):
        exporter.save_csv(tmp_path / "empty.csv")
    with pytest.raises(ValueError, match="没有可导出的推理记录"):
        exporter.save_json(tmp_path / "empty.json")

    assert not (tmp_path / "empty.csv").exists()
    assert not (tmp_path / "empty.json").exists()


def test_inference_exporter_record_count_resets_with_session(monkeypatch):
    _patch_exporter_defaults(monkeypatch)
    exporter = exporter_module.InferenceExporter()
    exporter.record({"fps": 10, "count": 1})

    assert exporter.record_count == 1
    exporter.clear()
    assert exporter.record_count == 0
