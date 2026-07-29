from pathlib import Path
from types import SimpleNamespace

from yolov8.gui.widgets import dataset_page as dataset_page_module
from yolov8.gui.widgets import dataset_page_augment_tabs as augment_module
from yolov8.gui.widgets import dataset_page_augment_presets as augment_presets_module
from yolov8.gui.widgets import dataset_page_augment_run as augment_run_module
from yolov8.gui.widgets.gui_defaults import get_gui_bool_default, get_gui_int_default


class _FakeSignal:
    def connect(self, callback):
        self._callback = callback

    def emit(self, *args):
        self._callback(*args)


class _FakeAugmentWorker:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.log_msg = _FakeSignal()
        self.progress = _FakeSignal()
        self.result_ready = _FakeSignal()
        self.cancelled = _FakeSignal()
        self.error_occurred = _FakeSignal()
        self.finished = _FakeSignal()

    def isRunning(self):
        return False

    def start(self):
        return None


class _RunningAugmentWorker:
    def __init__(self):
        self.interrupted = False

    def isRunning(self):
        return True

    def requestInterruption(self):
        self.interrupted = True


def test_dataset_page_augment_preset_center(qtbot, monkeypatch):
    preset_store = [
        SimpleNamespace(
            preset_id="preset_001",
            name="夜间巡检增强",
            task_type="detect",
            updated_at="2026-04-24 10:00:00",
            strategies={
                "flip_h": True,
                "flip_v": False,
                "rotate": True,
                "bright": True,
                "hsv": False,
                "noise": True,
                "blur": False,
                "scale": False,
                "cutout": True,
                "mosaic": False,
            },
            num_per_image=4,
            copy_original=False,
            note="phase16",
            summary="detect | 已启用 5 种增强，每图 4 次。",
        )
    ]

    def fake_list(task_type="", **_kwargs):
        if task_type and task_type not in {"detect", ""}:
            return []
        return list(preset_store)

    def fake_save(name, preset_id="", **kwargs):
        record = SimpleNamespace(
            preset_id=preset_id or "preset_saved",
            name=name,
            task_type=kwargs["task_type"],
            updated_at="2026-04-24 10:05:00",
            strategies=dict(kwargs["strategies"]),
            num_per_image=kwargs["num_per_image"],
            copy_original=kwargs["copy_original"],
            note=kwargs.get("note", ""),
            summary="已保存",
        )
        preset_store[:] = [record]
        return record

    monkeypatch.setattr(augment_module, "list_dataset_augmentation_presets", fake_list)
    monkeypatch.setattr(augment_module, "save_dataset_augmentation_preset", fake_save)
    monkeypatch.setattr(
        augment_module,
        "compare_dataset_augmentation_preset",
        lambda *_args, **_kwargs: SimpleNamespace(
            preset_id="preset_001",
            preset_name="夜间巡检增强",
            task_type="detect",
            enabled_only_in_preset=["rotate"],
            enabled_only_in_current=["mosaic"],
            changed_values=["每图增强次数：4 -> 2"],
            summary="当前增强配置与预设存在差异。",
        ),
    )

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)

    assert page._build_augment_tab.__func__.__module__.endswith("dataset_page_augment_tabs")
    assert page._a_preset_combo.count() >= 2
    assert page._a_num.value() == get_gui_int_default(
        "dataset_augmentation.copies_per_image"
    )
    assert page._a_copy_orig.isChecked() == get_gui_bool_default(
        "dataset_augmentation.copy_original"
    )
    assert page._aug_flip_h.isChecked() == get_gui_bool_default(
        "dataset_augmentation.flip_h_enabled"
    )
    assert page._aug_flip_v.isChecked() == get_gui_bool_default(
        "dataset_augmentation.flip_v_enabled"
    )
    assert page._aug_mosaic.isChecked() == get_gui_bool_default(
        "dataset_augmentation.mosaic_enabled"
    )

    page._a_preset_name_edit.setText("白天巡检增强")
    page._aug_flip_h.setChecked(True)
    page._aug_rotate.setChecked(False)
    page._aug_mosaic.setChecked(True)
    page._a_num.setValue(2)
    page._a_copy_orig.setChecked(True)
    page._save_augmentation_preset()

    assert page._a_preset_status.text().startswith("预设已保存")

    page._a_preset_combo.setCurrentIndex(1)
    page._apply_augmentation_preset()
    assert page._a_num.value() == 2
    assert page._aug_mosaic.isChecked()

    page._compare_augmentation_preset()
    text = page._a_log.toPlainText()
    assert "增强策略预设对比" in text
    assert "仅预设开启" in text


def test_dataset_page_augment_preset_feedback_uses_configured_toast_duration(
    qtbot, monkeypatch
):
    defaults = {
        "dataset_page_augment.toast_error_message_max_chars": 4,
        "dataset_page_augment.toast_error_duration_ms": 1400,
        "dataset_page_augment.toast_success_duration_ms": 1200,
        "dataset_page_augment.toast_warning_duration_ms": 1300,
    }
    monkeypatch.setattr(
        augment_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    monkeypatch.setattr(augment_module, "list_dataset_augmentation_presets", lambda **_kwargs: [])
    notifications = []
    monkeypatch.setattr(
        augment_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    page._a_preset_combo.clear()
    page._a_preset_combo.addItem("请选择预设", "")

    page._save_augmentation_preset()
    assert notifications[-1][1] == "WARN"
    assert notifications[-1][2] == 1300

    record = SimpleNamespace(
        preset_id="preset_saved",
        name="night",
        task_type="detect",
        strategies=page._current_augmentation_preset_payload()["strategies"],
        num_per_image=page._a_num.value(),
        copy_original=page._a_copy_orig.isChecked(),
        summary="saved",
    )
    monkeypatch.setattr(
        augment_module,
        "save_dataset_augmentation_preset",
        lambda *_args, **_kwargs: record,
    )

    page._a_preset_name_edit.setText("night")
    page._save_augmentation_preset()
    assert notifications[-1][1] == "OK"
    assert notifications[-1][2] == 1200


def test_dataset_page_augment_run_feedback_uses_configured_preview_and_duration(
    qtbot, monkeypatch, tmp_path
):
    defaults = {
        "dataset_page_augment.toast_error_message_max_chars": 4,
        "dataset_page_augment.toast_error_duration_ms": 1400,
        "dataset_page_augment.toast_success_duration_ms": 1200,
        "dataset_page_augment.toast_warning_duration_ms": 1300,
        "dataset_page_augment.toast_info_duration_ms": 1100,
    }
    monkeypatch.setattr(
        augment_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    monkeypatch.setattr(augment_module, "_AugmentThread", _FakeAugmentWorker)
    notifications = []
    monkeypatch.setattr(
        augment_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    page._a_img_path = str(tmp_path / "images")
    page._a_lbl_path = str(tmp_path / "labels")
    page._aug_flip_h.setChecked(True)

    page._on_augment_run()
    page._thread.error_occurred.emit("abcdefghij")
    assert notifications[-1][0].endswith("abcd...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400

    page._thread.result_ready.emit({"augmented_images": 7})
    assert notifications[-1][1] == "OK"
    assert notifications[-1][2] == 1200


def test_dataset_page_augment_prevents_overlap_and_supports_cancel(
    qtbot, monkeypatch
):
    defaults = {
        "dataset_page_augment.toast_warning_duration_ms": 1300,
        "dataset_page_augment.toast_info_duration_ms": 1100,
    }
    monkeypatch.setattr(
        augment_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    monkeypatch.setattr(augment_module, "list_dataset_augmentation_presets", lambda **_kwargs: [])
    notifications = []
    monkeypatch.setattr(
        augment_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )
    page = dataset_page_module.DatasetPage()
    qtbot.addWidget(page)
    running = _RunningAugmentWorker()
    page._thread = running

    page._on_augment_run()
    assert page._thread is running
    assert notifications[-1] == ("已有数据集任务正在运行", "WARN", 1300)

    page._a_cancel_btn.setEnabled(True)
    page._on_augment_cancel()
    assert running.interrupted is True
    assert page._a_cancel_btn.isEnabled() is False
    assert notifications[-1] == ("正在取消数据增强...", "INFO", 1100)


def test_dataset_page_augment_feedback_has_no_inline_toast_or_error_slice():
    preset_source = Path(augment_presets_module.__file__).read_text(encoding="utf-8")
    run_source = Path(augment_run_module.__file__).read_text(encoding="utf-8")

    assert "_augment_tabs_facade().ToastNotification.show_message" not in preset_source
    assert "_augment_tabs_facade().ToastNotification.show_message" not in run_source
    assert "message[:50]" not in run_source
