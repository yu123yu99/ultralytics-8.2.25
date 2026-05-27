from pathlib import Path

import numpy as np

from yolov8.gui.widgets import calibration_page as calibration_page_module
from yolov8.gui.widgets import calibration_page_helpers as calibration_helpers_module
from yolov8.gui.widgets.gui_defaults import get_gui_float_default, get_gui_int_default


def _assert_no_known_mojibake(text: str) -> None:
    bad_tokens = ("鈥", "鈴", "鉂", "閳", "閴", "鏍囧", "鎽勫", "鍍忕礌")
    assert not any(token in text for token in bad_tokens)
    assert not any(0xE000 <= ord(char) <= 0xF8FF for char in text)


def test_calibration_page_uses_extracted_helpers_and_sections(qtbot):
    page = calibration_page_module.CalibrationPage()
    qtbot.addWidget(page)

    assert page is not None
    assert calibration_page_module._CaptureThread.__module__.endswith(
        "calibration_page_helpers"
    )
    assert calibration_page_module._CalibThread.__module__.endswith(
        "calibration_page_helpers"
    )
    assert page._setup_ui.__module__.endswith("calibration_page_sections")
    assert page._grp_style.__module__.endswith("calibration_page_sections")
    assert page._btn_start is not None
    assert page._cam_idx.value() == get_gui_int_default("calibration.camera_index")
    assert page._board_w_sb.value() == get_gui_int_default("calibration.board_width")
    assert page._board_h_sb.value() == get_gui_int_default("calibration.board_height")
    assert page._sq_size_sb.value() == get_gui_float_default("calibration.square_size_mm")
    assert page._target_sb.value() == get_gui_int_default("calibration.target_frames")
    assert page._progress_bar.maximum() == get_gui_int_default("calibration.target_frames")
    assert page._preview_lbl.text() == "点击“开始预览”以打开摄像头"
    assert page._status_lbl.text() == "就绪：请先配置标定板参数并开始预览"


def test_calibration_page_reset_clears_runtime_state(qtbot):
    page = calibration_page_module.CalibrationPage()
    qtbot.addWidget(page)

    page._obj_points = [object(), object()]
    page._img_points = [object()]
    page._image_size = (640, 480)
    page._calib_result_K = object()
    page._calib_result_dist = object()
    page._target_frames = 12
    page._progress_bar.setValue(3)
    page._btn_calib.setEnabled(True)
    page._btn_save.setEnabled(True)

    page._on_reset()

    assert page._obj_points == []
    assert page._img_points == []
    assert page._image_size is None
    assert page._calib_result_K is None
    assert page._calib_result_dist is None
    assert page._progress_bar.value() == 0
    assert page._progress_lbl.text() == "已采集 0 / 12 张有效标定图像"
    assert page._status_lbl.text() == "已重置标定状态，请重新开始预览。"
    assert page._btn_calib.isEnabled() is False
    assert page._btn_save.isEnabled() is False


def test_calibration_page_result_text_is_stable_chinese(qtbot):
    page = calibration_page_module.CalibrationPage()
    qtbot.addWidget(page)

    matrix = np.array(
        [
            [600.0, 0.0, 320.0],
            [0.0, 610.0, 240.0],
            [0.0, 0.0, 1.0],
        ]
    )
    dist = np.array([[0.1, -0.02, 0.0, 0.0, 0.001]])
    page._image_size = (640, 480)
    page._obj_points = [np.zeros((54, 3), dtype=np.float32) for _ in range(6)]

    page._on_calib_done(
        0.4567,
        matrix,
        dist,
        "标定完成，RMS 重投影误差 = 0.4567 px",
    )

    text = page._result_text.toPlainText()
    assert "相机标定结果" in text
    assert "RMS 重投影误差: 0.4567 px" in text
    assert "相机内参矩阵 K" in text
    assert "畸变系数 dist" in text
    assert "图像尺寸: 640 x 480" in text
    assert "有效采集帧数: 6" in text
    assert page._btn_save.isEnabled() is True
    _assert_no_known_mojibake(text)


def test_calibration_page_save_uses_gui_config_manager(qtbot, monkeypatch, tmp_path):
    instances = []
    messages = []

    class _DummyConfig:
        def __init__(self):
            self.values = {}
            self.saved = False
            self.config_path = tmp_path / "config.yaml"
            instances.append(self)

        def set(self, key, value):
            self.values[key] = value

        def save(self):
            self.saved = True

    monkeypatch.setattr(calibration_page_module, "GUIConfigManager", _DummyConfig)
    monkeypatch.setattr(
        calibration_page_module.QMessageBox,
        "information",
        lambda *args, **kwargs: messages.append(args),
    )

    page = calibration_page_module.CalibrationPage()
    qtbot.addWidget(page)
    page._calib_result_K = np.array(
        [
            [600.12346, 0.0, 320.12346],
            [0.0, 610.12346, 240.12346],
            [0.0, 0.0, 1.0],
        ]
    )
    page._calib_result_dist = np.array([[0.1234567, -0.2222222]])

    page._on_save()

    config = instances[-1]
    assert config.saved is True
    assert config.values["vision.camera.fx"] == 600.1235
    assert config.values["vision.camera.fy"] == 610.1235
    assert config.values["vision.camera.cx"] == 320.1235
    assert config.values["vision.camera.cy"] == 240.1235
    assert config.values["vision.camera.dist"] == [0.123457, -0.222222]
    assert str(tmp_path / "config.yaml") in messages[-1][2]


def test_calibration_page_sources_have_no_known_mojibake():
    paths = (
        Path(calibration_page_module.__file__),
        Path(calibration_helpers_module.__file__),
    )

    for path in paths:
        _assert_no_known_mojibake(path.read_text(encoding="utf-8"))
