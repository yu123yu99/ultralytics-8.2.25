from __future__ import annotations

from types import SimpleNamespace

from yolov8.gui.utils.qss_loader import load_stylesheet
from yolov8.gui.widgets.version_control_dialog import (
    VersionControlDialog,
    _SemanticVersionThread,
)


def _source_dirs(tmp_path):
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    return images, labels


def test_version_control_dialog_has_theme_safe_empty_state(qtbot, qapp, tmp_path) -> None:
    images, labels = _source_dirs(tmp_path)
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    try:
        dialog = VersionControlDialog(str(images), str(labels))
        qtbot.addWidget(dialog)

        assert dialog.windowTitle() == "数据集版本管理"
        assert dialog.list_versions.count() == 0
        assert dialog.text_detail.toPlainText() == "暂无历史版本"
        assert dialog.btn_create.icon().cacheKey() != 0
        assert dialog.btn_compare.icon().cacheKey() != 0
        assert dialog.btn_rollback.icon().cacheKey() != 0
        assert dialog.btn_cancel.icon().cacheKey() != 0
        assert dialog.btn_cancel.isEnabled() is False
        assert dialog.btn_compare.isEnabled() is False
        assert dialog.btn_rollback.isEnabled() is False
        assert dialog.text_detail.styleSheet() == ""
        assert dialog.versions_dir.endswith(dialog.settings.semantic_repository_subdir)
    finally:
        qapp.setStyleSheet(previous_stylesheet)


def test_semantic_version_worker_reports_create_result() -> None:
    class Manager:
        def create_version(self, **payload):
            should_cancel = payload.pop("should_cancel")
            assert callable(should_cancel)
            assert payload == {"name": "baseline"}
            return SimpleNamespace(version_id="v1", snapshot_path="snapshot/v1")

    worker = _SemanticVersionThread(Manager(), "create", {"name": "baseline"})  # type: ignore[arg-type]
    results: list[dict] = []
    errors: list[str] = []
    worker.result_ready.connect(results.append)
    worker.error_occurred.connect(errors.append)

    worker.run()

    assert results == [
        {"operation": "create", "version_id": "v1", "snapshot_path": "snapshot/v1"}
    ]
    assert errors == []


def test_semantic_version_worker_surfaces_rollback_error() -> None:
    class Manager:
        last_rollback_result = {"error": "integrity mismatch"}

        def rollback_to_version(self, **payload):
            should_cancel = payload.pop("should_cancel")
            assert callable(should_cancel)
            assert payload == {"version_id": "v1"}
            return False

    worker = _SemanticVersionThread(Manager(), "rollback", {"version_id": "v1"})  # type: ignore[arg-type]
    results: list[dict] = []
    errors: list[str] = []
    worker.result_ready.connect(results.append)
    worker.error_occurred.connect(errors.append)

    worker.run()

    assert results == []
    assert errors == ["integrity mismatch"]


def test_semantic_version_worker_reports_cancellation_separately() -> None:
    from yolov8.data.dataset_versioning import DatasetVersionCancelled

    class Manager:
        def create_version(self, **payload):
            assert callable(payload["should_cancel"])
            raise DatasetVersionCancelled("cancelled")

    worker = _SemanticVersionThread(Manager(), "create", {"name": "baseline"})  # type: ignore[arg-type]
    results: list[dict] = []
    errors: list[str] = []
    cancelled: list[bool] = []
    worker.result_ready.connect(results.append)
    worker.error_occurred.connect(errors.append)
    worker.cancelled.connect(lambda: cancelled.append(True))

    worker.run()

    assert cancelled == [True]
    assert results == []
    assert errors == []


def test_semantic_version_worker_does_not_misreport_committed_result() -> None:
    class Manager:
        def create_version(self, **_payload):
            return SimpleNamespace(version_id="v1", snapshot_path="snapshot/v1")

    worker = _SemanticVersionThread(Manager(), "create", {"name": "baseline"})  # type: ignore[arg-type]
    results: list[dict] = []
    cancelled: list[bool] = []
    worker.result_ready.connect(results.append)
    worker.cancelled.connect(lambda: cancelled.append(True))
    worker.requestInterruption()

    worker.run()

    assert results == [
        {"operation": "create", "version_id": "v1", "snapshot_path": "snapshot/v1"}
    ]
    assert cancelled == []


def test_version_dialog_minimum_size_preserves_action_text(qtbot, tmp_path) -> None:
    images, labels = _source_dirs(tmp_path)
    dialog = VersionControlDialog(str(images), str(labels))
    qtbot.addWidget(dialog)
    dialog.resize(dialog.minimumSize())
    dialog.show()
    qtbot.waitExposed(dialog)

    for button in (dialog.btn_create, dialog.btn_compare, dialog.btn_rollback):
        assert button.width() >= button.sizeHint().width()
        assert button.height() >= button.sizeHint().height()


def test_version_dialog_blocks_close_while_worker_runs(
    qtbot, monkeypatch, tmp_path
) -> None:
    from yolov8.gui.widgets import version_control_dialog as module

    class RunningThread:
        def __init__(self) -> None:
            self.interrupted = False
            self.wait_ms = 0

        @staticmethod
        def isRunning() -> bool:
            return True

        def requestInterruption(self) -> None:
            self.interrupted = True

        def wait(self, milliseconds: int) -> bool:
            self.wait_ms = milliseconds
            return False

    class CloseEvent:
        def __init__(self) -> None:
            self.accepted = None

        def accept(self) -> None:
            self.accepted = True

        def ignore(self) -> None:
            self.accepted = False

    messages: list[str] = []
    monkeypatch.setattr(
        module.QMessageBox,
        "information",
        lambda _parent, _title, message: messages.append(message),
    )
    images, labels = _source_dirs(tmp_path)
    dialog = VersionControlDialog(str(images), str(labels))
    qtbot.addWidget(dialog)
    thread = RunningThread()
    dialog._thread = thread  # type: ignore[assignment]
    event = CloseEvent()

    dialog.closeEvent(event)  # type: ignore[arg-type]

    assert event.accepted is False
    assert thread.interrupted is True
    assert thread.wait_ms == dialog.settings.ui_close_wait_ms
    assert messages and "后台" in messages[0]
