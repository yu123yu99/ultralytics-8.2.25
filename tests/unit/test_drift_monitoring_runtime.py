from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from yolov8.data.drift_metrics import (
    jensen_shannon_distance,
    kl_divergence,
)
from yolov8.data.drift_tracker import DriftTracker


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)


def _image(path: Path, bgr: tuple[int, int, int], *, width: int = 32) -> None:
    image = np.full((24, width, 3), bgr, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def _settings(tmp_path: Path, **overrides) -> DictConfig:
    values: dict[str, object] = {
        "data.drift.bins": 16,
        "data.drift.baseline_file": str(tmp_path / "baseline.json"),
        "data.drift.report_dir": str(tmp_path / "reports"),
        "data.drift.history_file": str(tmp_path / "history.json"),
        "data.drift.retrain.ticket_file": str(tmp_path / "pending_retrain.json"),
        "data.drift.alert_enabled": False,
        "data.drift.persist_reports": True,
    }
    values.update(overrides)
    return DictConfig(values)


def test_drift_configuration_is_synchronized() -> None:
    sections = []
    for relative_path in CONFIG_FILES:
        document = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        sections.append(document["data"]["drift"])

    assert all(section == sections[0] for section in sections[1:])
    assert sections[0]["primary_metric"] == "jensen_shannon_distance"
    assert sections[0]["warning_threshold"] < sections[0]["severe_threshold"]


def test_distribution_metrics_are_symmetric_bounded_and_validated() -> None:
    left = [0.8, 0.2, 0.0]
    right = [0.1, 0.2, 0.7]
    forward = jensen_shannon_distance(left, right, epsilon=1e-12)
    reverse = jensen_shannon_distance(right, left, epsilon=1e-12)

    assert 0.0 <= forward <= 1.0
    assert forward == pytest.approx(reverse)
    assert kl_divergence(left, right, epsilon=1e-12) != pytest.approx(
        kl_divergence(right, left, epsilon=1e-12)
    )
    with pytest.raises(ValueError, match="negative"):
        jensen_shannon_distance([1.0, -1.0], [1.0, 0.0], epsilon=1e-12)


def test_tracker_calibrates_stable_and_shifted_real_image_distributions(
    tmp_path,
) -> None:
    source = tmp_path / "source"
    stable = tmp_path / "stable"
    shifted = tmp_path / "shifted"
    for directory in (source, stable, shifted):
        directory.mkdir()
    for index in range(10):
        _image(source / f"source_{index}.jpg", (80, 80, 80))
        _image(stable / f"stable_{index}.jpg", (80, 80, 80))
        _image(shifted / f"shifted_{index}.jpg", (0, 0, 240), width=64)

    tracker = DriftTracker(cfg=_settings(tmp_path))
    stable_result = tracker.compare_directories(source, stable)
    shifted_result = tracker.compare_directories(source, shifted)

    assert stable_result["level"] == "normal"
    assert stable_result["jensen_shannon_distance"] == pytest.approx(0.0)
    assert stable_result["threshold_source"] == "baseline_bootstrap"
    assert shifted_result["level"] == "severe"
    assert (
        shifted_result["jensen_shannon_distance"] > shifted_result["severe_threshold"]
    )
    assert shifted_result["source_evidence"]["coverage"] == 1.0
    assert shifted_result["target_evidence"]["coverage"] == 1.0


def test_tracker_sampling_does_not_mutate_numpy_global_random_state(tmp_path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    for index in range(5):
        _image(images / f"{index}.jpg", (index * 20, 40, 60))
    tracker = DriftTracker(cfg=_settings(tmp_path))

    np.random.seed(1234)
    tracker.analyze_distribution(images, max_samples=2)
    observed = np.random.random()
    np.random.seed(1234)
    expected = np.random.random()

    assert observed == expected


def test_partial_decode_coverage_makes_result_inconclusive(tmp_path) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    target.mkdir()
    _image(source / "a.jpg", (40, 40, 40))
    _image(source / "b.jpg", (50, 50, 50))
    _image(target / "valid.jpg", (40, 40, 40))
    (target / "broken.jpg").write_bytes(b"not-an-image")

    tracker = DriftTracker(cfg=_settings(tmp_path))
    result = tracker.compare_directories(source, target)

    assert result["status"] == "inconclusive"
    assert result["level"] == "unknown"
    assert result["drift_detected"] is False
    assert result["target_evidence"]["coverage"] == pytest.approx(0.5)
    assert result["target_evidence"]["failed_images"] == 1
    assert result["target_evidence"]["failures"][0]["path"].endswith("broken.jpg")


def test_baseline_round_trip_and_feature_signature_guard(tmp_path) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    target.mkdir()
    for index in range(8):
        _image(source / f"s{index}.jpg", (70, 70, 70))
        _image(target / f"t{index}.jpg", (70, 70, 70))

    tracker = DriftTracker(cfg=_settings(tmp_path))
    baseline = tracker.create_baseline(source)
    with pytest.raises(FileExistsError, match="基线已存在"):
        tracker.create_baseline(source)
    tracker.create_baseline(source, overwrite=True)
    comparison = tracker.compare_to_baseline(
        target,
        persist=True,
        dispatch_actions=False,
    )

    assert Path(baseline["baseline_file"]).is_file()
    assert comparison["level"] == "normal"
    assert Path(comparison["report_path"]).is_file()
    history = json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))
    assert history["comparisons"][-1]["comparison_id"] == comparison["comparison_id"]

    mismatched = DriftTracker(
        bins=8,
        cfg=_settings(tmp_path),
    )
    with pytest.raises(ValueError, match="特征签名"):
        mismatched.compare_to_baseline(target, dispatch_actions=False)


def test_severe_drift_queues_one_persistent_retrain_request(
    tmp_path,
    monkeypatch,
) -> None:
    from yolov8.core.autonomous_mlops import AutonomousMLOps

    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    target.mkdir()
    for index in range(8):
        _image(source / f"s{index}.jpg", (90, 90, 90))
        _image(target / f"t{index}.jpg", (0, 230, 0), width=64)
    data_config = tmp_path / "data.yaml"
    data_config.write_text(
        "path: .\ntrain: images\nval: images\nnames: [item]\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        AutonomousMLOps,
        "existing_instance",
        classmethod(lambda cls: None),
    )
    cfg = _settings(
        tmp_path,
        **{
            "data.drift.retrain.enabled": True,
            "data.drift.retrain.data_config": str(data_config),
        },
    )
    tracker = DriftTracker(cfg=cfg)

    first = tracker.monitor_directories(source, target, persist=True)
    second = tracker.monitor_directories(source, target, persist=False)

    assert first["retrain"]["status"] == "pending"
    assert first["retrain"]["requested"] is True
    assert second["retrain"]["status"] == "pending_existing"
    assert second["retrain"]["requested"] is False
    ticket = json.loads((tmp_path / "pending_retrain.json").read_text(encoding="utf-8"))
    report = json.loads(Path(first["report_path"]).read_text(encoding="utf-8"))
    assert ticket["status"] == "pending"
    assert ticket["data_config"] == str(data_config.resolve())
    assert ticket["report_path"] == first["report_path"]
    assert report["retrain"]["status"] == "pending"


def test_autonomous_mlops_consumes_persistent_data_drift_ticket(
    tmp_path,
    monkeypatch,
) -> None:
    import yolov8.core.autonomous_mlops as mlops_module

    ticket = tmp_path / "pending_retrain.json"
    data_config = tmp_path / "data.yaml"
    data_config.write_text("names: [item]\n", encoding="utf-8")
    ticket.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "pending",
                "reason": "data_drift(js=0.5)",
                "data_config": str(data_config),
            }
        ),
        encoding="utf-8",
    )

    sentinel = SimpleNamespace(
        on_drift=lambda callback: None,
        start=lambda: None,
        stop=lambda: None,
    )
    monkeypatch.setattr(
        mlops_module.DriftSentinel,
        "instance",
        classmethod(lambda cls, **kwargs: sentinel),
    )
    monkeypatch.setattr(
        mlops_module,
        "event_bus",
        SimpleNamespace(publish=lambda *args, **kwargs: None),
    )

    mlops = mlops_module.AutonomousMLOps(
        max_auto_trains=2,
        data_drift_ticket_file=str(ticket),
    )
    mlops._ingest_data_drift_ticket()

    tasks = mlops.get_tasks()
    updated = json.loads(ticket.read_text(encoding="utf-8"))
    assert len(tasks) == 1
    assert tasks[0].trigger_reason == "data_drift(js=0.5)"
    assert updated["status"] == "queued"
    assert updated["task_id"] == tasks[0].task_id


def test_autonomous_mlops_rejects_invalid_persistent_ticket(
    tmp_path,
    monkeypatch,
) -> None:
    import yolov8.core.autonomous_mlops as mlops_module

    ticket = tmp_path / "pending_retrain.json"
    ticket.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "pending",
                "reason": "data_drift",
                "data_config": str(tmp_path / "missing.yaml"),
            }
        ),
        encoding="utf-8",
    )
    sentinel = SimpleNamespace(
        on_drift=lambda callback: None,
        start=lambda: None,
        stop=lambda: None,
    )
    monkeypatch.setattr(
        mlops_module.DriftSentinel,
        "instance",
        classmethod(lambda cls, **kwargs: sentinel),
    )

    mlops = mlops_module.AutonomousMLOps(
        max_auto_trains=2,
        data_drift_ticket_file=str(ticket),
    )
    mlops._ingest_data_drift_ticket()

    updated = json.loads(ticket.read_text(encoding="utf-8"))
    assert mlops.get_tasks() == []
    assert updated["status"] == "rejected"
    assert "data_config" in updated["error"]
