from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QStyle

from yolov8.gui.dialogs.dataset_version_dialog import (
    DataIngestVersionDialog,
    _IngestThread,
    _VersionThread,
)
from yolov8.gui.widgets.dataset_page_workers_core import _ConvertThread


def test_dataset_ingest_dialog_exposes_complete_pyside_workflow(qtbot) -> None:
    dialog = DataIngestVersionDialog()
    qtbot.addWidget(dialog)

    assert dialog.windowTitle() == "数据导入与版本恢复"
    assert dialog.minimumWidth() == dialog.ingest_settings.ui_min_width
    assert dialog.minimumHeight() == dialog.ingest_settings.ui_min_height
    assert dialog.tabs.count() == 2
    assert dialog.btn_ingest.icon().cacheKey() != 0
    assert dialog.btn_snap.icon().cacheKey() != 0
    assert dialog.btn_roll.icon().cacheKey() != 0
    assert dialog.btn_ingest_cancel.icon().cacheKey() != 0
    assert dialog.btn_version_cancel.icon().cacheKey() != 0
    assert dialog.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon).isNull() is False
    assert dialog.overwrite_check.isChecked() is False


def test_ingest_worker_delegates_and_reports_result(monkeypatch, tmp_path: Path) -> None:
    from yolov8.data import format_ingester as module

    calls: list[tuple[str, str, bool]] = []

    def convert(self, source, output, **kwargs):
        calls.append((source, output, kwargs["overwrite"]))
        assert callable(kwargs["should_cancel"])
        return {"status": "ok", "success": 1}

    monkeypatch.setattr(module.FormatIngester, "convert_voc_to_yolo", convert)
    worker = _IngestThread("voc", str(tmp_path / "source"), str(tmp_path / "out"), True)
    results: list[dict] = []
    errors: list[str] = []
    worker.result_ready.connect(results.append)
    worker.error_occurred.connect(errors.append)

    worker.run()

    assert calls == [(str(tmp_path / "source"), str(tmp_path / "out"), True)]
    assert results == [{"status": "ok", "success": 1}]
    assert errors == []


def test_dataset_convert_worker_reports_cancellation_separately(
    monkeypatch,
    tmp_path: Path,
) -> None:
    from yolov8.data import format_ingester as module

    def cancel(*_args, **_kwargs):
        raise module.IngestCancelled("cancelled")

    monkeypatch.setattr(module.FormatIngester, "convert_coco_to_yolo", cancel)
    worker = _ConvertThread(
        "COCO->YOLO",
        str(tmp_path / "source.json"),
        str(tmp_path / "out"),
    )
    cancelled: list[str] = []
    errors: list[str] = []
    completed: list[str] = []
    worker.cancelled.connect(cancelled.append)
    worker.error_occurred.connect(errors.append)
    worker.finished_ok.connect(completed.append)

    worker.run()

    assert cancelled == ["格式转换已取消"]
    assert errors == []
    assert completed == []


def test_version_worker_uses_selected_repository(monkeypatch, tmp_path: Path) -> None:
    from yolov8.data import version_manager as module

    calls: list[tuple[str, str, str]] = []

    def create(self, message, **kwargs):
        calls.append((str(self.root_data), str(self.repo_dir), message))
        assert callable(kwargs["should_cancel"])
        return {"version_id": "v_test", "file_count": 1}

    monkeypatch.setattr(module.DatasetVersionManager, "create_snapshot", create)
    dataset = tmp_path / "dataset"
    repository = tmp_path / "repository"
    dataset.mkdir()
    worker = _VersionThread(
        "snapshot",
        str(dataset),
        str(repository),
        message="baseline",
    )
    results: list[dict] = []
    worker.result_ready.connect(results.append)

    worker.run()

    assert calls == [(str(dataset), str(repository.resolve()), "baseline")]
    assert results == [
        {"version_id": "v_test", "file_count": 1, "operation": "snapshot"}
    ]


def test_version_worker_does_not_misreport_committed_snapshot(
    monkeypatch, tmp_path: Path
) -> None:
    from yolov8.data import version_manager as module

    monkeypatch.setattr(
        module.DatasetVersionManager,
        "create_snapshot",
        lambda *_args, **_kwargs: {"version_id": "v_committed", "file_count": 1},
    )
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    worker = _VersionThread("snapshot", str(dataset), str(tmp_path / "repository"))
    results: list[dict] = []
    cancelled: list[bool] = []
    worker.result_ready.connect(results.append)
    worker.cancelled.connect(lambda: cancelled.append(True))
    worker.requestInterruption()

    worker.run()

    assert results == [
        {"version_id": "v_committed", "file_count": 1, "operation": "snapshot"}
    ]
    assert cancelled == []


def test_ingest_backend_error_restores_controls(qtbot, tmp_path: Path) -> None:
    source = tmp_path / "empty_voc"
    source.mkdir()
    dialog = DataIngestVersionDialog()
    qtbot.addWidget(dialog)
    dialog.ing_src.setText(str(source))
    dialog.ing_dst.setText(str(tmp_path / "labels"))

    dialog._run_ingest()
    qtbot.waitUntil(lambda: dialog.btn_ingest.isEnabled(), timeout=3000)

    assert dialog.ingest_status.text() == "转换失败"
    assert dialog.ingest_status.objectName() == "StatusErrorLabel"
    assert "转换失败" in dialog.ing_log.toPlainText()
    assert dialog.ingest_progress.isHidden()
    assert dialog.btn_ingest_cancel.isEnabled() is False


def test_dialog_minimum_size_keeps_action_text_visible(qtbot) -> None:
    dialog = DataIngestVersionDialog()
    qtbot.addWidget(dialog)
    dialog.resize(dialog.minimumSize())
    dialog.show()
    qtbot.waitExposed(dialog)

    for button in (dialog.btn_ingest, dialog.btn_snap, dialog.btn_roll):
        assert button.width() >= button.sizeHint().width()
        assert button.height() >= button.sizeHint().height()
    assert dialog.ingest_status.geometry().intersects(dialog.btn_ingest.geometry()) is False
    dialog.tabs.setCurrentIndex(1)
    qtbot.wait(10)
    assert dialog.version_status.geometry().intersects(dialog.btn_roll.geometry()) is False


def test_close_requests_worker_interruption(qtbot) -> None:
    class RunningThread:
        def __init__(self) -> None:
            self.interrupted = False
            self.wait_ms = 0

        def isRunning(self) -> bool:
            return True

        def requestInterruption(self) -> None:
            self.interrupted = True

        def wait(self, milliseconds: int) -> bool:
            self.wait_ms = milliseconds
            return True

    class CloseEvent:
        def __init__(self) -> None:
            self.accepted = False

        def accept(self) -> None:
            self.accepted = True

        def ignore(self) -> None:
            self.accepted = False

    dialog = DataIngestVersionDialog()
    qtbot.addWidget(dialog)
    thread = RunningThread()
    dialog._ingest_thread = thread  # type: ignore[assignment]
    event = CloseEvent()

    dialog.closeEvent(event)  # type: ignore[arg-type]

    assert thread.interrupted is True
    assert thread.wait_ms >= dialog.ingest_settings.ui_close_wait_ms
    assert event.accepted is True


def test_dataset_page_convert_worker_accepts_actual_combo_values(
    monkeypatch, tmp_path: Path
) -> None:
    from yolov8.data import format_ingester as ingest_module
    from yolov8.gui.widgets.dataset_page_workers_core import _ConvertThread

    calls: list[tuple[str, str, str, bool]] = []

    def result(format_name: str, source: str, output: str, overwrite: bool) -> dict:
        calls.append((format_name, source, output, overwrite))
        return {
            "status": "ok",
            "success": 1,
            "converted_images": 1,
            "annotations_written": 2,
            "annotations_skipped": 0,
            "classes_file": str(tmp_path / "classes.txt"),
            "report_file": str(tmp_path / "report.json"),
        }

    monkeypatch.setattr(
        ingest_module.FormatIngester,
        "convert_coco_to_yolo",
        lambda self, source, output, **kwargs: result(
            "coco", source, output, kwargs["overwrite"]
        ),
    )
    monkeypatch.setattr(
        ingest_module.FormatIngester,
        "convert_voc_to_yolo",
        lambda self, source, output, **kwargs: result(
            "voc", source, output, kwargs["overwrite"]
        ),
    )
    finished: list[str] = []
    errors: list[str] = []
    for combo_value in ("COCO->YOLO", "VOC->YOLO"):
        worker = _ConvertThread(combo_value, "source", "output", overwrite=True)
        worker.finished_ok.connect(finished.append)
        worker.error_occurred.connect(errors.append)
        worker.run()

    assert calls == [
        ("coco", "source", "output", True),
        ("voc", "source", "output", True),
    ]
    assert finished == [str(tmp_path / "report.json")] * 2
    assert errors == []
