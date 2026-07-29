from __future__ import annotations

import csv
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from yolov8.utils.plugin_manager import Plugin, PluginManager
from yolov8.utils import recent_items_manager as recent_items_module
from yolov8.utils.recent_items_manager import RecentItemsManager
from yolov8.utils.report_generator import InferenceReportGenerator
from yolov8.utils.simple_tracker import SimpleTracker


class DemoPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__("demo", "1.2.3")
        self.cleaned = False

    def cleanup(self) -> None:
        self.cleaned = True

    def ping(self, value: str) -> str:
        return f"pong:{value}"


def test_utility_imports_keep_one_canonical_config_and_path_module() -> None:
    utils_package = importlib.import_module("yolov8.utils")
    config_module = importlib.import_module("yolov8.utils.config")
    path_module = importlib.import_module("yolov8.utils.path")

    assert utils_package.config is config_module
    assert utils_package.path is path_module
    assert "utils.common_init" not in sys.modules
    assert "utils.config" not in sys.modules
    assert "utils.path" not in sys.modules


def test_plugin_manager_enable_disable_statistics_are_idempotent() -> None:
    manager = PluginManager()
    plugin = DemoPlugin()

    assert manager.register_plugin(plugin) is True
    assert manager.disable_plugin("demo") is True
    assert manager.disable_plugin("demo") is True
    assert manager.enable_plugin("demo") is True
    assert manager.enable_plugin("demo") is True

    stats = manager.get_statistics()
    assert stats["total_plugins_loaded"] == 1
    assert stats["total_plugins_enabled"] == 2
    assert stats["total_plugins_disabled"] == 1
    assert stats["enabled_plugins"] == 1
    assert manager.call_plugin_method("demo", "ping", "ok") == "pong:ok"

    assert manager.unregister_plugin("demo") is True
    assert plugin.cleaned is True


class PathHelper:
    def __init__(self, report_dir):
        self.report_dir = report_dir

    def get_report_dir(self, create: bool = True):
        if create:
            self.report_dir.mkdir(parents=True, exist_ok=True)
        return self.report_dir


def test_report_generator_csv_handles_rows_with_extra_keys(tmp_path) -> None:
    generator = InferenceReportGenerator(PathHelper(tmp_path))

    csv_path = generator.generate_csv(
        [
            {"fps": 30.0, "targets": 1},
            {"fps": 28.5, "targets": 2, "inference_time": 12.3},
        ]
    )

    with open(csv_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert rows[1]["inference_time"] == "12.3"


def test_report_generator_returns_empty_csv_for_empty_history(tmp_path) -> None:
    generator = InferenceReportGenerator(PathHelper(tmp_path))

    assert generator.generate_csv([]) == ""


def test_report_generator_markdown_includes_class_summary(tmp_path) -> None:
    generator = InferenceReportGenerator(PathHelper(tmp_path))

    report_path = generator.generate_markdown(
        [
            {"fps": 30.0, "targets": 1, "inference_time": 10.0, "class_counts": {"person": 2}},
            {
                "fps": 24.0,
                "targets": 2,
                "inference_time": 14.0,
                "detections": [{"label": "person"}, {"class_name": "helmet"}],
            },
        ],
        {"model_path": "weights/best.pt", "source": "camera-1", "device": "cuda:0"},
    )

    report_text = Path(report_path).read_text(encoding="utf-8")
    assert "## 4." in report_text
    assert "person" in report_text
    assert "3" in report_text
    assert "helmet" in report_text


def test_recent_items_manager_persists_deduplicated_limited_items(tmp_path) -> None:
    storage_file = tmp_path / "recent.json"
    manager = RecentItemsManager(max_items=2, storage_file=str(storage_file))

    manager.add_model("weights/a.pt", "A")
    manager.add_model("weights/b.pt", "B")
    manager.add_model("weights/a.pt", "A2")

    models = manager.get_recent_models()
    assert [item["path"] for item in models] == ["weights/a.pt", "weights/b.pt"]
    assert models[0]["name"] == "A2"

    reloaded = RecentItemsManager(max_items=2, storage_file=str(storage_file))
    assert [item["path"] for item in reloaded.get_recent_models()] == ["weights/a.pt", "weights/b.pt"]

    payload = json.loads(storage_file.read_text(encoding="utf-8"))
    assert "last_updated" in payload


def test_recent_items_manager_default_storage_uses_configured_path(monkeypatch, tmp_path) -> None:
    configured_path = tmp_path / "state" / "recent.json"

    class ConfiguredPathHelper:
        def get_path(self, key: str, default: str = "", create: bool = False):
            assert key == "paths.recent_items.file"
            assert default
            assert create is False
            return configured_path

    monkeypatch.setattr(recent_items_module, "path_helper", ConfiguredPathHelper())

    manager = RecentItemsManager(max_items=1)

    assert manager.storage_file == configured_path
    assert configured_path.parent.exists()


def test_simple_tracker_computes_velocity_from_list_positions() -> None:
    tracker = SimpleTracker(iou_threshold=0.1, max_age=2)
    first = tracker.update(
        [{"bbox": (0, 0, 10, 10), "confidence": 0.9, "position_3d": [0.0, 0.0, 0.0]}]
    )
    second = tracker.update(
        [{"bbox": (1, 1, 11, 11), "confidence": 0.8, "position_3d": [1.0, 0.0, 0.0]}]
    )

    assert first[0]["track_id"] == second[0]["track_id"]
    np.testing.assert_allclose(second[0]["velocity"], np.array([30.0, 0.0, 0.0]))


def test_simple_tracker_uses_configurable_frame_rate_for_velocity() -> None:
    tracker = SimpleTracker(iou_threshold=0.1, max_age=2, frame_rate=10.0)
    tracker.update([{"bbox": (0, 0, 10, 10), "position_3d": [0.0, 0.0, 0.0]}])
    second = tracker.update([{"bbox": (1, 1, 11, 11), "position_3d": [1.0, 0.0, 0.0]}])

    np.testing.assert_allclose(second[0]["velocity"], np.array([10.0, 0.0, 0.0]))


def test_simple_tracker_does_not_reuse_track_across_classes() -> None:
    tracker = SimpleTracker(iou_threshold=0.1, max_age=2)
    first = tracker.update(
        [{"bbox": (0, 0, 10, 10), "class_id": 0, "label": "person"}]
    )
    second = tracker.update(
        [{"bbox": (0, 0, 10, 10), "class_id": 1, "label": "vehicle"}]
    )

    assert first[0]["track_id"] != second[0]["track_id"]


def test_simple_tracker_reuses_track_for_same_class() -> None:
    tracker = SimpleTracker(iou_threshold=0.1, max_age=2)
    first = tracker.update(
        [{"bbox": (0, 0, 10, 10), "class_id": 0, "label": "person"}]
    )
    second = tracker.update(
        [{"bbox": (1, 1, 11, 11), "class_id": 0, "label": "person"}]
    )

    assert first[0]["track_id"] == second[0]["track_id"]


def test_simple_tracker_preserves_input_order_for_mixed_matched_and_new_detections() -> None:
    tracker = SimpleTracker(iou_threshold=0.1, max_age=2)
    first = tracker.update(
        [{"bbox": (0, 0, 10, 10), "class_id": 0, "label": "existing"}]
    )

    second = tracker.update(
        [
            {"bbox": (30, 30, 40, 40), "class_id": 0, "label": "new"},
            {"bbox": (1, 1, 11, 11), "class_id": 0, "label": "existing"},
        ]
    )

    assert [item["label"] for item in second] == ["new", "existing"]
    assert second[0]["track_id"] != first[0]["track_id"]
    assert second[1]["track_id"] == first[0]["track_id"]


def test_simple_tracker_rejects_invalid_frame_rate() -> None:
    with pytest.raises(ValueError, match="frame_rate"):
        SimpleTracker(frame_rate=0)


def test_simple_tracker_rejects_invalid_bbox_shape() -> None:
    tracker = SimpleTracker()

    with pytest.raises(ValueError, match="bbox"):
        tracker.update([{"bbox": (0, 0, 10)}])
