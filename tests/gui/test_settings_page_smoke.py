from PySide6.QtWidgets import QWidget

from yolov8.gui.widgets import settings_page as settings_page_module


def test_settings_page_uses_extracted_helpers_and_sections(qtbot, monkeypatch):
    monkeypatch.setattr(settings_page_module.SettingsPage, "_load_backup_cfg", lambda self: None)
    monkeypatch.setattr(settings_page_module.SettingsPage, "_refresh_backup_list", lambda self: None)

    page = settings_page_module.SettingsPage()
    qtbot.addWidget(page)

    assert page is not None
    assert settings_page_module._BackupThread.__module__.endswith(
        "settings_page_helpers"
    )
    assert settings_page_module._RestoreThread.__module__.endswith(
        "settings_page_helpers"
    )
    assert page._build_ui.__module__.endswith("settings_page_sections")
    assert page._build_basic_tab.__module__.endswith("settings_page_sections")
    assert page._build_backup_tab.__module__.endswith("settings_page_sections")
    assert page._tabs.count() == 2
    assert hasattr(page, "_legacy_install_all_btn")
    assert hasattr(page, "_legacy_install_status")
    assert hasattr(page, "_ecosystem_install_all_btn")
    assert hasattr(page, "_ecosystem_install_status")
    assert hasattr(page, "_yolo_support_table")
    assert hasattr(page, "_ppyoloe_export_python_edit")
    assert page._ecosystem_install_buttons["ppyoloe"].text() == "准备/修复"
    assert page._ppyoloe_cancel_btn.text() == "取消"
    assert page._ppyoloe_cancel_btn.isEnabled() is False
    assert page._yolo_support_table.rowCount() > 0
    assert page._yolo_support_table.columnCount() == 12
    assert page.findChild(QWidget, "SettingsScrollBody") is not None


def test_settings_page_can_request_ppyoloe_prepare_cancellation(qtbot, monkeypatch):
    monkeypatch.setattr(settings_page_module.SettingsPage, "_load_backup_cfg", lambda self: None)
    monkeypatch.setattr(settings_page_module.SettingsPage, "_refresh_backup_list", lambda self: None)

    class _Thread:
        stopped = False
        running = True

        def isRunning(self):
            return self.running

        def request_stop(self):
            self.stopped = True

        def wait(self, timeout_ms):
            self.running = False
            return True

    page = settings_page_module.SettingsPage()
    qtbot.addWidget(page)
    thread = _Thread()
    page._ecosystem_install_thread = thread

    page._cancel_ppyoloe_runtime_prepare()

    assert thread.stopped is True
    assert "正在取消" in page._ecosystem_install_status.text()


def test_settings_page_save_values_updates_config(qtbot, monkeypatch):
    monkeypatch.setattr(settings_page_module.SettingsPage, "_load_backup_cfg", lambda self: None)
    monkeypatch.setattr(settings_page_module.SettingsPage, "_refresh_backup_list", lambda self: None)

    page = settings_page_module.SettingsPage()
    qtbot.addWidget(page)

    saved = {}

    monkeypatch.setattr(page._config, "set_model_path", lambda value: saved.__setitem__("model_path", value))
    monkeypatch.setattr(page._config, "set", lambda key, value: saved.__setitem__(key, value))
    monkeypatch.setattr(page._config, "save", lambda: saved.__setitem__("_saved", True))

    page._model_path_edit.setText("demo.pt")
    page._device_combo.setCurrentIndex(page._device_combo.findData("cpu"))
    page._imgsz_spin.setValue(512)
    page._half_check.setChecked(True)
    page._conf_box.setValue(0.33)
    page._iou_box.setValue(0.55)
    page._maxdet_spin.setValue(99)
    page._train_imgsz_spin.setValue(896)
    page._train_cache_combo.setCurrentIndex(page._train_cache_combo.findData("ram"))
    page._legacy_runtime_edits["yolov5"].setText("D:/legacy/yolov5")
    page._legacy_runtime_edits["yolov7"].setText("D:/legacy/yolov7")
    page._ecosystem_runtime_edits["yolox"].setText("D:/ecosystem/yolox")
    page._ecosystem_runtime_edits["yolov4"].setText("D:/ecosystem/yolov4")
    page._ppyoloe_export_python_edit.setText("D:/ppyoloe-export/python.exe")

    page._save_values()

    assert saved["model_path"] == "demo.pt"
    assert saved["prediction.device"] == "cpu"
    assert saved["prediction.imgsz"] == 512
    assert saved["prediction.max_det"] == 99
    assert saved["training.imgsz"] == 896
    assert saved["training.batch"] == saved["training.batch_size"]
    assert saved["training.lr0"] == saved["training.learning_rate"]
    assert saved["training.cache"] == "ram"
    assert saved["legacy_runtime.yolov5.root"] == "D:/legacy/yolov5"
    assert saved["legacy_runtime.yolov7.root"] == "D:/legacy/yolov7"
    assert saved["ecosystem_runtime.yolox.root"] == "D:/ecosystem/yolox"
    assert saved["ecosystem_runtime.yolov4.root"] == "D:/ecosystem/yolov4"
    assert saved["ecosystem_runtime.ppyoloe.export_python"] == "D:/ppyoloe-export/python.exe"
    assert saved["_saved"] is True


def test_settings_page_support_matrix_contains_yolo26(qtbot, monkeypatch):
    monkeypatch.setattr(settings_page_module.SettingsPage, "_load_backup_cfg", lambda self: None)
    monkeypatch.setattr(settings_page_module.SettingsPage, "_refresh_backup_list", lambda self: None)

    page = settings_page_module.SettingsPage()
    qtbot.addWidget(page)

    families = [
        page._yolo_support_table.item(row, 0).text()
        for row in range(page._yolo_support_table.rowCount())
        if page._yolo_support_table.item(row, 0) is not None
    ]

    assert "YOLO26" in families
