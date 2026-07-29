from pathlib import Path

from PySide6.QtWidgets import QPushButton, QStyle, QStyleOptionButton

from yolov8.gui.widgets import control_bar as control_bar_module
from yolov8.gui.widgets.control_bar import ControlBar
from yolov8.gui.widgets import status_bar as status_bar_module
from yolov8.utils.common import path as path_module


PROJECT_ROOT = Path(__file__).resolve().parents[2]
StatusBarWidget = status_bar_module.StatusBarWidget


def _button_content_fits(button: QPushButton) -> bool:
    option = QStyleOptionButton()
    option.initFrom(button)
    content_rect = button.style().subElementRect(
        QStyle.SubElement.SE_PushButtonContents,
        option,
        button,
    )
    required_width = button.fontMetrics().horizontalAdvance(button.text())
    if not button.icon().isNull():
        required_width += button.iconSize().width() + 4
    return required_width <= content_rect.width()


def test_control_bar_recovers_from_missing_config_default(qtbot, monkeypatch, tmp_path):
    weights_dir = tmp_path / "yolov8" / "weights"
    weights_dir.mkdir(parents=True)
    (weights_dir / "manual_custom.pt").write_bytes(b"manual")

    class _DummyConfig:
        def get_model_path(self, default: str = "yolov8/weights/yolov8n.pt") -> str:
            return "yolov8/weights/missing_default.pt"

        def get_prediction_params(self):
            return {"conf": 0.25}

    class _PathHelper:
        project_root = tmp_path

        def get_gui_ptfiles_dir(self):
            return weights_dir

    monkeypatch.setattr(control_bar_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(path_module, "get_path_helper", lambda: _PathHelper())

    bar = control_bar_module.ControlBar()
    qtbot.addWidget(bar)

    assert bar._model_combo.currentData() == "yolov8/weights/manual_custom.pt"
    assert bar._model_combo.findText("missing_default.pt") < 0


def test_control_bar_run_state_chip_tracks_start_stop(qtbot):
    bar = ControlBar()
    qtbot.addWidget(bar)

    started = []
    stopped = []
    bar.start_requested.connect(started.append)
    bar.stop_requested.connect(lambda: stopped.append(True))

    assert bar._run_state_chip.text() == "待机"

    bar._on_start_stop()
    assert bar._run_state_chip.text() == "推理中"
    assert bar._btn_start.text() == "停止"
    assert not bar._btn_start.icon().isNull()
    assert started == [0]

    bar._on_start_stop()
    assert bar._run_state_chip.text() == "待机"
    assert bar._btn_start.text() == "开始"
    assert not bar._btn_start.icon().isNull()
    assert stopped == [True]

    bar._on_start_stop()
    bar.force_stop_ui()
    assert bar._run_state_chip.text() == "待机"
    assert bar._btn_start.text() == "开始"


def test_control_bar_reflows_without_overflow(qtbot):
    bar = ControlBar()
    qtbot.addWidget(bar)
    bar.show()

    for width, expected_mode in ((1440, "wide"), (1280, "compact"), (911, "narrow")):
        bar.resize(width, 44)
        qtbot.waitUntil(lambda mode=expected_mode: bar.layout_mode == mode)
        qtbot.wait(20)
        confidence = bar._conf_slider.value()
        expected_confidence_text = {
            "wide": f"置信度: {confidence}%",
            "compact": f"阈值 {confidence}%",
            "narrow": f"{confidence}%",
        }[expected_mode]
        assert bar._conf_label.text() == expected_confidence_text
        visible_children = [
            child
            for child in (
                bar._title_label,
                bar._subtitle_label,
                bar._run_state_chip,
                bar._model_label,
                bar._model_combo,
                bar._source_label,
                bar._cam_combo,
                bar._btn_refresh_cam,
                bar._btn_open_file,
                bar._conf_label,
                bar._conf_slider,
                bar._btn_rec,
                bar._btn_start,
            )
            if child.isVisible()
        ]
        assert bar.minimumSizeHint().width() <= width
        assert all(bar.rect().contains(child.geometry()) for child in visible_children)
        ordered_children = sorted(
            visible_children, key=lambda child: child.geometry().left()
        )
        assert all(
            left.geometry().right() < right.geometry().left()
            for left, right in zip(ordered_children, ordered_children[1:])
        )
        assert all(
            _button_content_fits(button)
            for button in visible_children
            if isinstance(button, QPushButton) and button.text()
        )

    assert not bar._title_label.isVisible()
    assert not bar._subtitle_label.isVisible()
    assert not bar._model_label.isVisible()
    assert not bar._source_label.isVisible()
    assert bar._btn_refresh_cam.text() == ""
    assert bar._btn_open_file.text() == ""
    assert bar._btn_rec.text() == "录制"
    assert all(
        not button.icon().isNull()
        for button in (bar._btn_refresh_cam, bar._btn_open_file, bar._btn_start)
    )


def test_control_bar_public_start_stop_commands_are_idempotent(qtbot):
    bar = ControlBar()
    qtbot.addWidget(bar)
    started = []
    stopped = []
    bar.start_requested.connect(started.append)
    bar.stop_requested.connect(lambda: stopped.append(True))

    assert bar.request_start() is True
    assert bar.request_start() is False
    assert started == [0]
    assert bar.request_stop() is True
    assert bar.request_stop() is False
    assert stopped == [True]


def test_control_bar_replaces_visible_file_source_and_starts_latest_file(
    qtbot, monkeypatch
):
    bar = ControlBar()
    qtbot.addWidget(bar)
    selections = iter(("D:/samples/bus.jpg", "D:/samples/bus.mp4"))
    monkeypatch.setattr(
        control_bar_module.QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *args, **kwargs: (next(selections), "")),
    )

    bar.open_media_file()
    assert bar._source == "D:/samples/bus.jpg"
    assert bar._cam_combo.currentText() == "文件 · bus.jpg"

    bar.open_media_file()
    assert bar._source == "D:/samples/bus.mp4"
    assert bar._cam_combo.currentData() == "D:/samples/bus.mp4"
    assert bar._cam_combo.currentText() == "文件 · bus.mp4"
    assert "bus.jpg" not in [
        bar._cam_combo.itemText(i) for i in range(bar._cam_combo.count())
    ]

    started = []
    bar.start_requested.connect(started.append)
    bar.request_start()
    assert started == ["D:/samples/bus.mp4"]


def test_control_bar_camera_scan_keeps_selected_file_source(qtbot):
    bar = ControlBar()
    qtbot.addWidget(bar)
    bar.set_source("D:/samples/bus.mp4")

    bar._on_cam_scan_done([("摄像头 2", 2)])

    assert bar._source == "D:/samples/bus.mp4"
    assert bar._cam_combo.currentData() == "D:/samples/bus.mp4"
    assert bar._cam_combo.currentText() == "文件 · bus.mp4"


def test_control_bar_can_switch_from_file_back_to_camera(qtbot):
    bar = ControlBar()
    qtbot.addWidget(bar)
    bar.set_source("D:/samples/bus.mp4")

    bar.set_source(2)

    assert bar._source == 2
    assert bar._cam_combo.currentData() == 2
    assert bar._cam_combo.currentText() == "摄像头 2"
    assert "当前摄像头: 2" in bar._cam_combo.toolTip()


def test_control_bar_model_switching_locks_model_combo(qtbot):
    bar = ControlBar()
    qtbot.addWidget(bar)

    selected_path = str(
        bar._model_combo.currentData() or "yolov8/weights/runtime_best.pt"
    )

    assert bar.model_switching is False
    assert bar._model_combo.isEnabled() is True

    bar.set_model_switching(True, selected_path)

    assert bar.model_switching is True
    assert bar._model_combo.isEnabled() is False
    assert Path(selected_path).name in bar._model_combo.toolTip()

    bar.refresh_model_list(preferred_model_path=selected_path)

    assert bar.model_switching is True
    assert bar._model_combo.isEnabled() is False
    assert Path(selected_path).name in bar._model_combo.toolTip()

    bar.set_model_switching(False)

    assert bar.model_switching is False
    assert bar._model_combo.isEnabled() is True


def test_status_bar_metric_pills_update_values(qtbot):
    bar = StatusBarWidget()
    qtbot.addWidget(bar)

    assert bar._fps_label.objectName() == "StatusPill"
    assert bar._count_label.objectName() == "StatusPill"
    assert bar._vram_label.objectName() == "StatusPill"
    assert (
        bar._version_label.text() == f"YOLO 视觉中枢  v{status_bar_module.__version__}"
    )

    bar.update_stats({"fps": 23.4, "count": 7, "vram_pct": 72})

    assert bar._fps_label.text() == "FPS: 23.4"
    assert bar._count_label.text() == "目标数: 7"
    assert bar._vram_label.text() == "显存: 72%"
    assert bar._vram_label.property("status") == "warning"

    bar.set_status("Running")
    assert bar._status_label.text() == "推理中 — 运行正常"
    assert bar._dot.objectName() == "StatusDot"

    bar.set_status("Stopped")
    assert bar._status_label.text() == "已停止 — 待机"
    assert bar._dot.objectName() == "StatusDotIdle"
    bar.stop()


def test_status_bar_uses_configured_thresholds_and_stops_timers(qtbot, monkeypatch):
    values = {
        "status_bar.clock_interval_ms": 2500,
        "status_bar.fps_history_size": 12,
        "status_bar.vram_warning_pct": 65,
        "status_bar.vram_danger_pct": 85,
        "status_bar.pulse_duration_ms": 700,
    }
    monkeypatch.setattr(
        status_bar_module, "get_gui_int_default", lambda key: values[key], raising=False
    )

    bar = StatusBarWidget()
    qtbot.addWidget(bar)

    assert bar._clock_timer.interval() == 2500
    assert bar._fps_trend._data.maxlen == 12
    assert bar._vram_thresholds == (65, 85)
    assert bar._fps_trend.objectName() == "StatusFpsTrend"

    bar.update_stats({"vram_pct": 66})
    assert bar._vram_label.property("status") == "warning"
    bar.update_stats({"vram_pct": 86})
    assert bar._vram_label.property("status") == "danger"

    bar.set_status("Running")
    assert bar._dot_anim is not None
    assert bar._dot_anim.duration() == 700

    bar.stop()
    assert not bar._clock_timer.isActive()
    assert bar._dot_anim is None


def test_status_bar_styles_are_theme_owned():
    source = (PROJECT_ROOT / "yolov8" / "gui" / "widgets" / "status_bar.py").read_text(
        encoding="utf-8"
    )
    assert "#00E5FF" not in source
    assert "gui.chart.bg_color" not in source

    for theme_name in ("command_center.qss", "command_center_light.qss"):
        qss = (PROJECT_ROOT / "yolov8" / "gui" / "styles" / theme_name).read_text(
            encoding="utf-8"
        )
        block = qss[qss.index("QWidget#StatusFpsTrend") :]
        assert "qproperty-trendBackground" in block
        assert "qproperty-trendLine" in block

    light_qss = (
        PROJECT_ROOT / "yolov8" / "gui" / "styles" / "command_center_light.qss"
    ).read_text(encoding="utf-8")
    first_pill_block = light_qss[
        light_qss.index("QLabel#StatusPill {") : light_qss.index(
            "/* VideoCard", light_qss.index("QLabel#StatusPill {")
        )
    ]
    assert "rgba(15, 23, 42" not in first_pill_block
