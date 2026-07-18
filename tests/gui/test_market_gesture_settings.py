from PySide6.QtWidgets import QDialog

from yolov8.gui.widgets import market_gesture_settings as settings_module


class _Config:
    def __init__(self):
        self.values = {
            "plugins.gesture.enabled": False,
            "plugins.gesture.camera_index": 0,
            "plugins.gesture.camera_index_min": 0,
            "plugins.gesture.camera_index_max": 15,
            "plugins.gesture.sensitivity": 0.7,
            "plugins.gesture.tracking_sensitivity": 0.5,
            "plugins.gesture.sensitivity_min": 0.0,
            "plugins.gesture.sensitivity_max": 1.0,
            "plugins.gesture.sensitivity_step": 0.05,
            "plugins.gesture.sensitivity_decimals": 2,
            "plugins.gesture.max_num_hands": 1,
            "plugins.gesture.max_num_hands_min": 1,
            "plugins.gesture.max_num_hands_max": 4,
            "plugins.gesture.supported_gestures": ["thumbs_up", "thumbs_down", "open_palm"],
            "plugins.gesture.available_actions": [
                "start_detect",
                "stop_detect",
                "take_screenshot",
            ],
            "plugins.gesture.gesture_map": {
                "thumbs_up": "start_detect",
                "thumbs_down": "stop_detect",
                "open_palm": "take_screenshot",
            },
            "plugins.gesture.mapping_table_height": 128,
            "plugins.gesture.preview": {"dialog_width": 800},
        }
        self.saved = False

    def get(self, key, default=None):
        return self.values.get(key, default)

    def set(self, key, value):
        self.values[key] = value

    def save(self):
        self.saved = True
        return True


def test_gesture_settings_persist_camera_confidence_and_mapping(qtbot):
    config = _Config()
    widget = settings_module.GestureSettingsWidget(config)
    qtbot.addWidget(widget)
    widget.load()

    widget._enabled.setChecked(True)
    widget._camera_index.setValue(2)
    widget._sensitivity.setValue(0.8)
    widget._tracking_sensitivity.setValue(0.65)
    widget._max_hands.setValue(2)
    action_combo = widget._mapping_table.cellWidget(2, 1)
    action_combo.setCurrentIndex(action_combo.findData("stop_detect"))
    widget.save()

    assert config.saved is True
    assert config.values["plugins.gesture.camera_index"] == 2
    assert config.values["plugins.gesture.sensitivity"] == 0.8
    assert config.values["plugins.gesture.tracking_sensitivity"] == 0.65
    assert config.values["plugins.gesture.max_num_hands"] == 2
    assert config.values["plugins.gesture.gesture_map"]["open_palm"] == "stop_detect"
    assert action_combo.currentText() == "停止检测"


def test_gesture_settings_opens_preview_for_selected_camera(qtbot, monkeypatch):
    opened = []

    class _FakePreviewDialog(QDialog):
        def __init__(self, camera_index, preview_config, parent=None):
            super().__init__(parent)
            opened.append((camera_index, preview_config))

        def show(self):
            opened.append("shown")

    monkeypatch.setattr(settings_module, "GestureCameraPreviewDialog", _FakePreviewDialog)
    widget = settings_module.GestureSettingsWidget(_Config())
    qtbot.addWidget(widget)
    widget.load()
    widget._camera_index.setValue(3)

    widget._open_preview()

    assert opened == [(3, {"dialog_width": 800}), "shown"]
