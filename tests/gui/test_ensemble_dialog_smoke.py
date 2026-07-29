from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QDialog, QFileDialog, QListWidgetItem, QMessageBox

from yolov8.gui.dialogs.ensemble_dialog import HybridEnsembleDialog


class _Config:
    def __init__(self):
        self.data = {
            "advanced_ensemble": {
                "default_fusion_method": "dynamic",
                "min_models": 2,
                "stacking_min_votes": 2,
                "adaptive_enabled": True,
                "adaptive_ema_alpha": 0.1,
                "performance_history_size": 100,
                "learning_max_images": 100,
                "learning_match_iou_threshold": 0.5,
                "learning_rate": 0.2,
                "learning_confidence_threshold": 0.001,
                "max_detections": 300,
                "shutdown_timeout_seconds": 30.0,
            },
            "prediction": {
                "conf": 0.33,
                "iou": 0.44,
                "device": "auto",
                "imgsz": 640,
                "half_precision": False,
            },
        }

    def get(self, key, default=None):
        value = self.data
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value


class _FakeThread(QThread):
    result_ready = Signal(object, list)
    error_occurred = Signal(str)

    def __init__(self, *args):
        parent = args[-1]
        super().__init__(parent)
        self.arguments = args[:-1]
        self.running = False
        self.interrupted = False
        self.deleted = False

    def start(self):
        self.running = True

    def isRunning(self):
        return self.running

    def requestInterruption(self):
        self.interrupted = True

    def deleteLater(self):
        self.deleted = True

    def succeed(self, results=None):
        image = QImage(100, 60, QImage.Format.Format_RGB888)
        image.fill(Qt.GlobalColor.black)
        self.result_ready.emit(image, results or [])
        self.running = False
        self.finished.emit()

    def fail(self, message):
        self.error_occurred.emit(message)
        self.running = False
        self.finished.emit()


class _ThreadFactory:
    def __init__(self):
        self.instances = []

    def __call__(self, *args):
        thread = _FakeThread(*args)
        self.instances.append(thread)
        return thread


def _add_model(dialog, path):
    item = QListWidgetItem(Path(path).name)
    item.setData(Qt.ItemDataRole.UserRole, str(path))
    dialog.model_list.addItem(item)
    dialog._update_model_count()


def _dialog(qtbot):
    factory = _ThreadFactory()
    dialog = HybridEnsembleDialog(
        config_manager=_Config(),
        thread_factory=factory,
    )
    qtbot.addWidget(dialog)
    return dialog, factory


def test_dialog_uses_configured_defaults_and_stable_layout(qtbot):
    dialog, _ = _dialog(qtbot)
    assert dialog.windowTitle() == "多模型融合推理"
    assert dialog.minimumWidth() == 760
    assert dialog.minimumHeight() == 560
    assert dialog.fusion_method.currentData() == "dynamic"
    assert dialog.conf.value() == 0.33
    assert dialog.iou.value() == 0.44
    assert dialog.canvas.minimumHeight() == 320
    assert dialog.btn_run.icon().isNull() is False


def test_dialog_adds_unique_models_and_removes_multiple_selection(
    qtbot, monkeypatch, tmp_path
):
    dialog, _ = _dialog(qtbot)
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    first.touch()
    second.touch()
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileNames",
        lambda *_args, **_kwargs: ([str(first), str(first), str(second)], ""),
    )
    dialog._add_model()
    assert dialog.model_list.count() == 2
    assert dialog.model_count_label.text() == "2 个模型"
    assert dialog._model_paths() == [str(first.resolve()), str(second.resolve())]

    for index in range(dialog.model_list.count()):
        dialog.model_list.item(index).setSelected(True)
    dialog._rm_model()
    assert dialog.model_list.count() == 0
    assert dialog.model_count_label.text() == "0 个模型"


def test_dialog_runs_worker_updates_preview_and_restores_controls(
    qtbot, monkeypatch, tmp_path
):
    dialog, factory = _dialog(qtbot)
    model_paths = [tmp_path / "a.pt", tmp_path / "b.pt"]
    for path in model_paths:
        path.touch()
        _add_model(dialog, path)
    image_path = tmp_path / "image.jpg"
    image_path.touch()
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *_args, **_kwargs: (str(image_path), ""),
    )
    dialog._pick_img()
    dialog.fusion_method.setCurrentIndex(
        dialog.fusion_method.findData("blending")
    )

    dialog._run()
    thread = factory.instances[-1]
    assert thread.arguments[0] == [str(path) for path in model_paths]
    assert thread.arguments[1] == str(image_path.resolve())
    assert thread.arguments[4] == "blending"
    assert dialog.btn_run.isEnabled() is False
    assert dialog.fusion_method.isEnabled() is False

    thread.succeed([{"cls": 0}, {"cls": 1}])
    assert dialog._thread is None
    assert dialog.btn_run.isEnabled() is True
    assert dialog.fusion_method.isEnabled() is True
    assert dialog.status_label.text() == "融合完成，共 2 个目标"
    assert dialog.canvas.pixmap().isNull() is False
    assert thread.deleted is True


def test_dialog_validation_errors_do_not_start_worker(qtbot, monkeypatch, tmp_path):
    dialog, factory = _dialog(qtbot)
    warnings = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, message: warnings.append((title, message)),
    )
    dialog._run()
    assert warnings[-1][0] == "模型不足"

    for name in ("a.pt", "b.pt"):
        path = tmp_path / name
        path.touch()
        _add_model(dialog, path)
    dialog._run()
    assert warnings[-1][0] == "图像不可用"
    assert factory.instances == []


def test_dialog_defers_reject_until_running_worker_finishes(qtbot, tmp_path):
    dialog, factory = _dialog(qtbot)
    for name in ("a.pt", "b.pt"):
        path = tmp_path / name
        path.touch()
        _add_model(dialog, path)
    image_path = tmp_path / "image.jpg"
    image_path.touch()
    dialog.img_path = str(image_path)
    dialog._run()
    thread = factory.instances[-1]

    dialog.reject()
    assert dialog._close_when_finished is True
    assert thread.interrupted is True
    assert dialog._thread is thread
    assert "释放模型" in dialog.status_label.text()

    thread.succeed()
    assert dialog._thread is None
    assert dialog.result() == QDialog.DialogCode.Rejected


def test_dialog_worker_error_is_visible_and_controls_recover(qtbot, tmp_path):
    dialog, factory = _dialog(qtbot)
    for name in ("a.pt", "b.pt"):
        path = tmp_path / name
        path.touch()
        _add_model(dialog, path)
    image_path = tmp_path / "image.jpg"
    image_path.touch()
    dialog.img_path = str(image_path)
    dialog._run()
    factory.instances[-1].fail("test failure")
    assert dialog.status_label.text() == "融合失败：test failure"
    assert dialog.canvas.text() == "未生成推理结果"
    assert dialog.btn_run.isEnabled() is True
