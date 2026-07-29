from __future__ import annotations

from PySide6.QtCore import QRect, Qt
from PySide6.QtWidgets import QStyle

from yolov8.gui.dialogs.drift_tracker_dialog import DriftTrackerDialog, _DriftThread


def test_drift_dialog_exposes_complete_baseline_workflow(qtbot) -> None:
    dialog = DriftTrackerDialog()
    qtbot.addWidget(dialog)

    assert dialog.windowTitle() == "数据分布漂移监测"
    assert dialog.btn_run.icon().cacheKey() != 0
    assert dialog.btn_save_baseline.icon().cacheKey() != 0
    assert dialog.btn_compare_baseline.icon().cacheKey() != 0
    assert dialog.btn_cancel.icon().cacheKey() != 0
    assert dialog.btn_cancel.toolTip() == "取消当前分析"
    assert (
        dialog.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay).isNull()
        is False
    )
    assert dialog.status_label.text() == "等待分析"


def test_drift_dialog_renders_evidence_threshold_and_actions(qtbot, tmp_path) -> None:
    dialog = DriftTrackerDialog()
    qtbot.addWidget(dialog)
    result = {
        "operation": "compare",
        "status": "ok",
        "level": "severe",
        "drift_assessment": "严重漂移",
        "primary_metric": "jensen_shannon_distance",
        "primary_value": 0.42,
        "warning_threshold": 0.1,
        "severe_threshold": 0.2,
        "threshold_source": "baseline_bootstrap",
        "source_evidence": {
            "coverage": 1.0,
            "successful_images": 8,
            "sampled_images": 8,
            "failures": [],
        },
        "target_evidence": {
            "coverage": 0.875,
            "successful_images": 7,
            "sampled_images": 8,
            "failures": [
                {"path": str(tmp_path / "broken.jpg"), "reason": "decode failed"}
            ],
        },
        "report_path": str(tmp_path / "report.json"),
        "alert": {"status": "published"},
        "retrain": {"status": "pending"},
    }

    dialog._on_result(result)

    assert dialog.status_label.text() == "严重漂移"
    assert dialog.status_label.objectName() == "StatusErrorLabel"
    assert "0.4200" in dialog.metric_label.text()
    assert "87.5%" in dialog.coverage_label.text()
    assert "baseline_bootstrap" in dialog.log_txt.toPlainText()
    assert "broken.jpg" in dialog.log_txt.toPlainText()
    assert "重训状态: pending" in dialog.log_txt.toPlainText()

    dialog.resize(dialog.minimumSize())
    dialog.show()
    qtbot.waitExposed(dialog)
    for label in (
        dialog.status_label,
        dialog.metric_label,
        dialog.threshold_label,
        dialog.coverage_label,
    ):
        required_height = (
            label.fontMetrics()
            .boundingRect(
                QRect(0, 0, label.width(), 1000),
                Qt.TextFlag.TextWordWrap,
                label.text(),
            )
            .height()
        )
        assert label.height() >= required_height


def test_drift_worker_delegates_to_monitoring_backend(monkeypatch, tmp_path) -> None:
    from yolov8.data import drift_tracker as tracker_module

    calls: list[tuple[str, str]] = []

    def monitor(self, source, target, **kwargs):
        calls.append((source, target))
        assert callable(kwargs["should_cancel"])
        return {"status": "ok"}

    monkeypatch.setattr(tracker_module.DriftTracker, "monitor_directories", monitor)
    worker = _DriftThread("compare", str(tmp_path / "source"), str(tmp_path / "target"))
    results: list[dict] = []
    worker.result_ready.connect(results.append)

    worker.run()

    assert calls == [(str(tmp_path / "source"), str(tmp_path / "target"))]
    assert results == [{"status": "ok", "operation": "compare"}]
