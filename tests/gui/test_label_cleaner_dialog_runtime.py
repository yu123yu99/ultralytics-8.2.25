from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QPushButton

from yolov8.data.label_cleaner_config import LabelCleanerSettings
from yolov8.gui.dialogs.label_cleaner_dialog import LabelCleanerDialog


SETTINGS = LabelCleanerSettings(
    device="cuda:0",
    confidence_threshold=0.4,
    iou_shift_threshold=0.55,
    missing_iou_threshold=0.2,
    class_match_iou_threshold=0.5,
    shutdown_timeout_ms=20,
)


def prepare_dialog_paths(dialog: LabelCleanerDialog, tmp_path: Path) -> None:
    model_path = tmp_path / "teacher.pt"
    image_dir = tmp_path / "images"
    label_dir = tmp_path / "labels"
    model_path.write_bytes(b"model")
    image_dir.mkdir()
    label_dir.mkdir()
    dialog.t_edit.setText(str(model_path))
    dialog.i_edit.setText(str(image_dir))
    dialog.l_edit.setText(str(label_dir))


def test_dialog_uses_configured_defaults_and_rejects_invalid_paths(
    qtbot,
    monkeypatch,
) -> None:
    dialog = LabelCleanerDialog(settings=SETTINGS)
    qtbot.addWidget(dialog)
    assert dialog.conf_spn.value() == 0.4
    assert dialog.iou_spn.value() == 0.55
    browse_buttons = [
        button
        for button in dialog.findChildren(QPushButton)
        if button.text() == "浏览"
    ]
    assert len(browse_buttons) == 3
    assert all(button.objectName() == "BtnSecondary" for button in browse_buttons)

    warnings = []
    monkeypatch.setattr(
        "yolov8.gui.dialogs.label_cleaner_dialog.QMessageBox.warning",
        lambda *args: warnings.append(args[2]),
    )
    dialog._run()
    assert warnings == ["请选择有效的教师模型文件。"]
    assert dialog.btn_run.isEnabled()
    assert dialog.thread_cln is None


def test_dialog_worker_injects_pooled_model_reports_result_and_restores_button(
    qtbot,
    monkeypatch,
    tmp_path: Path,
) -> None:
    dialog = LabelCleanerDialog(settings=SETTINGS)
    qtbot.addWidget(dialog)
    prepare_dialog_paths(dialog, tmp_path)

    def teacher(*_args, **_kwargs):
        return []

    model_calls = []
    audit_calls = []
    monkeypatch.setattr(
        "yolov8.utils.model_manager.model_manager.get_model",
        lambda path, device: model_calls.append((path, device)) or teacher,
    )

    def audit(cleaner, image_dir, label_dir, confidence, shift_iou, *, should_stop):
        audit_calls.append(
            (
                cleaner.model,
                image_dir,
                label_dir,
                confidence,
                shift_iou,
                callable(should_stop),
            )
        )
        return {
            "missing_labels": 2,
            "bounding_shift": 1,
            "class_confusion": 3,
            "processed_images": 4,
            "total_images": 5,
            "skipped_images": 1,
            "cancelled": False,
        }

    monkeypatch.setattr("yolov8.data.label_cleaner.LabelCleaner.audit_dataset", audit)
    dialog._run()
    assert not dialog.btn_run.isEnabled()
    qtbot.waitUntil(lambda: dialog.thread_cln is None, timeout=3000)

    assert dialog.btn_run.isEnabled()
    assert model_calls == [(str(tmp_path / "teacher.pt"), "cuda:0")]
    assert audit_calls == [
        (
            teacher,
            str(tmp_path / "images"),
            str(tmp_path / "labels"),
            0.4,
            0.55,
            True,
        )
    ]
    text = dialog.log_txt.toPlainText()
    assert "审计完成" in text
    assert "疑似漏标: 2" in text
    assert "处理图像: 4/5" in text


def test_dialog_worker_failure_restores_button_and_surfaces_error(
    qtbot,
    monkeypatch,
    tmp_path: Path,
) -> None:
    dialog = LabelCleanerDialog(settings=SETTINGS)
    qtbot.addWidget(dialog)
    prepare_dialog_paths(dialog, tmp_path)
    monkeypatch.setattr(
        "yolov8.utils.model_manager.model_manager.get_model",
        lambda *_args, **_kwargs: (lambda *_a, **_k: []),
    )
    monkeypatch.setattr(
        "yolov8.data.label_cleaner.LabelCleaner.audit_dataset",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("audit crashed")),
    )
    dialog._run()
    qtbot.waitUntil(lambda: dialog.thread_cln is None, timeout=3000)
    assert dialog.btn_run.isEnabled()
    assert "audit crashed" in dialog.log_txt.toPlainText()


def test_dialog_close_requests_interruption_and_ignores_timeout(qtbot) -> None:
    dialog = LabelCleanerDialog(settings=SETTINGS)
    qtbot.addWidget(dialog)

    class BusyThread:
        requested = False

        @staticmethod
        def isRunning() -> bool:
            return True

        def requestInterruption(self) -> None:
            self.requested = True

        @staticmethod
        def wait(_timeout: int) -> bool:
            return False

    thread = BusyThread()
    dialog.thread_cln = thread
    event = QCloseEvent()
    dialog.closeEvent(event)
    assert thread.requested is True
    assert event.isAccepted() is False
    assert "请稍后再关闭" in dialog.log_txt.toPlainText()
