from yolov8.gui.widgets.control_bar import ControlBar
from yolov8.gui.widgets.status_bar import StatusBarWidget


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


def test_status_bar_metric_pills_update_values(qtbot):
    bar = StatusBarWidget()
    qtbot.addWidget(bar)

    assert bar._fps_label.objectName() == "StatusPill"
    assert bar._count_label.objectName() == "StatusPill"
    assert bar._vram_label.objectName() == "StatusPill"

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
