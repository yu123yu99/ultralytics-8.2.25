from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from yolov8.utils.model_performance_tracker import ModelPerformanceTracker


def _config() -> dict[str, float | int]:
    return {
        "performance_tracking.alert_threshold": 0.05,
        "performance_tracking.min_fps": 10.0,
        "performance_tracking.max_latency": 0.2,
        "performance_tracking.min_precision": 0.5,
        "performance_tracking.min_recall": 0.5,
        "filesystem_persistence.retry_attempts": 2,
        "filesystem_persistence.retry_delay_seconds": 0,
    }


def _tracker(tmp_path: Path, model_path: str = "model.pt") -> ModelPerformanceTracker:
    return ModelPerformanceTracker(
        model_path,
        history_file=str(tmp_path / "history.json"),
        config=_config(),
    )


def test_history_publish_retries_transient_sharing_conflict(
    tmp_path,
    monkeypatch,
) -> None:
    tracker = _tracker(tmp_path)
    real_replace = Path.replace
    attempts = 0

    def transient_replace(self, destination):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("simulated sharing conflict")
        return real_replace(self, destination)

    monkeypatch.setattr(Path, "replace", transient_replace)

    record = tracker.record_metrics(map50=0.8, fps=30)

    assert record.map50 == 0.8
    assert attempts == 2
    assert len(json.loads((tmp_path / "history.json").read_text())["records"]) == 1
    assert not list(tmp_path.glob(".*.tmp"))


def test_persistent_publish_failure_rolls_back_memory_and_preserves_file(
    tmp_path,
    monkeypatch,
) -> None:
    tracker = _tracker(tmp_path)
    tracker.record_metrics(map50=0.8)
    history_path = tmp_path / "history.json"
    original = history_path.read_bytes()
    attempts = 0

    def fail_replace(_self, _destination):
        nonlocal attempts
        attempts += 1
        raise PermissionError("simulated persistent sharing conflict")

    monkeypatch.setattr(Path, "replace", fail_replace)

    with pytest.raises(PermissionError, match="persistent sharing conflict"):
        tracker.record_metrics(map50=0.7)

    assert attempts == 2
    assert [record.map50 for record in tracker.get_history()] == [0.8]
    assert history_path.read_bytes() == original
    assert not list(tmp_path.glob(".*.tmp"))


def test_concurrent_records_are_all_persisted(tmp_path) -> None:
    tracker = _tracker(tmp_path)
    workers = 8
    barrier = threading.Barrier(workers)

    def record(index: int) -> None:
        barrier.wait(timeout=5)
        tracker.record_metrics(map50=index / 10, fps=20 + index)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(record, range(workers)))

    payload = json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))
    assert len(tracker.get_history()) == workers
    assert len(payload["records"]) == workers
    assert sorted(item["map50"] for item in payload["records"]) == [
        index / 10 for index in range(workers)
    ]
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, True])
def test_record_rejects_invalid_metrics_without_mutating_history(
    tmp_path,
    value,
) -> None:
    tracker = _tracker(tmp_path)

    with pytest.raises(ValueError, match="finite non-negative"):
        tracker.record_metrics(map50=value)

    assert tracker.get_history() == []
    assert not (tmp_path / "history.json").exists()


def test_html_report_escapes_user_controlled_values(tmp_path) -> None:
    tracker = _tracker(tmp_path, model_path="<script>alert(1)</script>.pt")
    tracker.record_metrics(map50=0.8, metadata={"label": "<img src=x>"})

    report_path = Path(tracker.export_report_html(str(tmp_path / "report.html")))
    html = report_path.read_text(encoding="utf-8")

    assert "<script>" not in html
    assert "<img src=x>" not in html
    assert "&lt;script&gt;" in html
    assert not list(tmp_path.glob(".*.tmp"))
