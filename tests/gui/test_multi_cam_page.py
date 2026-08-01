import pytest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from yolov8.gui.widgets import multi_cam_page as multi_cam_page_module
from PySide6.QtGui import QImage, QPixmap
from yolov8.gui.core.multi_camera_runtime import ProcessedCameraFrame
from yolov8.gui.widgets.multi_cam_page_helpers import _resolve_startup_timeout


@pytest.fixture
def multi_cam_page(qtbot):
    page = multi_cam_page_module.MultiCamPage()
    qtbot.addWidget(page)
    return page


def test_multi_cam_page_initialization(multi_cam_page):
    assert multi_cam_page._cam_spin.value() == 2
    assert len(multi_cam_page._displays) == 2
    assert multi_cam_page_module._MultiCamThread.__module__.endswith(
        "multi_cam_page_helpers"
    )
    assert multi_cam_page._build_ui.__module__.endswith(
        "multi_cam_page_sections"
    )
    assert multi_cam_page._btn_run.text() == "开始"
    assert multi_cam_page._thread is None
    assert multi_cam_page._source_edit.text() == "0; 1"


def test_multi_cam_page_receives_alert_bridge_signal(qtbot, monkeypatch):
    received = []
    monkeypatch.setattr(
        multi_cam_page_module.MultiCamPage,
        "_on_alert_popup",
        lambda _self, payload: received.append(payload),
    )
    page = multi_cam_page_module.MultiCamPage()
    qtbot.addWidget(page)

    page._alert_bridge.trigger(
        {
            "rule_id": "rule-1",
            "rule_name": "restricted-area",
            "cam_id": 0,
        }
    )

    qtbot.waitUntil(lambda: len(received) == 1)
    assert received[0]["rule_id"] == "rule-1"


def test_multi_cam_page_disconnects_on_close_and_reconnects_on_show(
    qtbot,
    monkeypatch,
):
    received = []
    monkeypatch.setattr(
        multi_cam_page_module.MultiCamPage,
        "_on_alert_popup",
        lambda _self, payload: received.append(payload),
    )
    page = multi_cam_page_module.MultiCamPage()
    qtbot.addWidget(page)
    assert page._alert_bridge_connected is True

    page.close()
    assert page._alert_bridge_connected is False
    page._alert_bridge.trigger({"rule_id": "closed"})
    qtbot.wait(10)
    assert received == []

    page.show()
    qtbot.waitUntil(lambda: page._alert_bridge_connected)
    page._alert_bridge.trigger({"rule_id": "visible"})
    qtbot.waitUntil(lambda: len(received) == 1)
    assert received[0]["rule_id"] == "visible"


def test_multi_cam_alert_bridge_opens_popup_and_honors_mute(
    multi_cam_page,
    qtbot,
    monkeypatch,
):
    from yolov8.gui.widgets import alert_popup_window

    popups = []

    class FakePopup:
        def __init__(self, payload, parent=None):
            self.payload = payload
            self.parent = parent
            self.executed = False
            popups.append(self)

        def exec(self):
            self.executed = True

        def is_muted(self):
            return True

    monkeypatch.setattr(alert_popup_window, "AlertPopupWindow", FakePopup)
    frame = QPixmap(8, 8)
    frame.fill()
    multi_cam_page._latest_frames[0] = frame
    payload = {
        "rule_id": "rule-muted",
        "rule_name": "restricted-area",
        "cam_id": 0,
    }

    multi_cam_page._alert_bridge.trigger(payload)
    qtbot.waitUntil(lambda: len(popups) == 1)

    assert popups[0].executed is True
    assert popups[0].parent is multi_cam_page
    assert popups[0].payload["frame"] is frame
    assert multi_cam_page._muted_rules["rule-muted"] > 0

    multi_cam_page._alert_bridge.trigger(payload)
    qtbot.wait(20)
    assert len(popups) == 1


def test_multi_cam_page_spinbox_changes_grid(multi_cam_page, qtbot):
    assert len(multi_cam_page._displays) == 2

    multi_cam_page._cam_spin.setValue(4)
    qtbot.wait(50)

    assert len(multi_cam_page._displays) == 4
    for label in multi_cam_page._displays:
        assert "等待中" in label.text()


def test_reid_event_log_preserves_dynamic_text_and_inherits_theme(
    multi_cam_page,
):
    multi_cam_page._on_reid_event(
        "<i>from</i>",
        "<u>to</u>",
        "<b>person</b>",
        "<em>gid</em>",
    )

    plain_text = multi_cam_page._reid_log.toPlainText()
    rich_text = multi_cam_page._reid_log.toHtml().lower()
    assert "<i>from</i>" in plain_text
    assert "<u>to</u>" in plain_text
    assert "<b>person</b>" in plain_text
    assert "GID=<em>gid</em>" in plain_text
    for color in ("#6b7280", "#00e5ff", "#f59e0b", "#10b981", "#7c3aed"):
        assert color not in rich_text


def test_cleanup_thread_releases_memory(multi_cam_page):
    class FakeThread:
        pass

    multi_cam_page._thread = FakeThread()
    assert multi_cam_page._thread is not None

    multi_cam_page._cleanup_thread()
    assert multi_cam_page._thread is None


def test_on_frame_accepts_worker_qimage_and_keeps_ui_pixmap(multi_cam_page):
    image = QImage(16, 16, QImage.Format.Format_RGB888)
    image.fill(0)

    multi_cam_page._on_frame(0, image)

    assert isinstance(multi_cam_page._latest_frames[0], QPixmap)
    assert multi_cam_page._displays[0].pixmap() is not None


def test_multi_cam_page_error_feedback_uses_configured_preview_and_toast_duration(
    multi_cam_page,
    monkeypatch,
):
    defaults = {
        "multi_cam_page.status_error_preview_max_chars": 6,
        "multi_cam_page.toast_error_message_max_chars": 4,
        "multi_cam_page.toast_error_duration_ms": 1400,
    }
    monkeypatch.setattr(
        multi_cam_page_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        multi_cam_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    multi_cam_page._on_error("abcdefghij")

    assert multi_cam_page._stat_lbl.text().endswith("abcdef...")
    assert notifications[-1][0].endswith("abcd...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400


def test_multi_cam_page_finished_toast_uses_configured_duration(
    multi_cam_page,
    monkeypatch,
):
    monkeypatch.setattr(
        multi_cam_page_module,
        "get_gui_int_default",
        lambda key: {"multi_cam_page.toast_info_duration_ms": 1100}[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        multi_cam_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    multi_cam_page._on_finished()

    assert notifications[-1][1] == "INFO"
    assert notifications[-1][2] == 1100


def test_multi_cam_page_error_status_is_not_overwritten_by_finished(
    multi_cam_page,
    monkeypatch,
):
    defaults = {
        "multi_cam_page.status_error_preview_max_chars": 6,
        "multi_cam_page.toast_error_message_max_chars": 4,
        "multi_cam_page.toast_error_duration_ms": 1400,
        "multi_cam_page.toast_info_duration_ms": 1100,
    }
    monkeypatch.setattr(
        multi_cam_page_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        multi_cam_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    multi_cam_page._on_error("abcdefghij")
    error_status = multi_cam_page._stat_lbl.text()
    multi_cam_page._on_finished()

    assert multi_cam_page._stat_lbl.text() == error_status
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400


def test_multi_cam_page_has_no_inline_error_preview_slices():
    source = Path(multi_cam_page_module.__file__).read_text(encoding="utf-8")

    assert "msg[:60]" not in source
    assert "msg[:40]" not in source


def test_camera_source_parser_supports_index_rtsp_and_file_sources():
    sources = multi_cam_page_module._parse_camera_sources(
        "0; rtsp://127.0.0.1/live\nD:/videos/demo.mp4",
        4,
    )

    assert sources == ["0", "rtsp://127.0.0.1/live", "D:/videos/demo.mp4"]


def test_camera_source_parser_rejects_duplicates():
    with pytest.raises(ValueError, match="不能重复"):
        multi_cam_page_module._parse_camera_sources("0; 0", 4)


def test_multicam_thread_closes_unified_runtime_after_stop():
    class FakeConfig:
        values = {
            "multi_camera.startup_timeout_sec": 1.0,
            "multi_camera.idle_wait_sec": 0.001,
            "multi_camera.stats_interval_sec": 0.001,
            "multi_camera.online_frame_age_sec": 1.0,
        }

        def get(self, key, default=None):
            return self.values.get(key, default)

    class FakeRuntime:
        def __init__(self):
            self.started = False
            self.closed = False

        def start(self):
            self.started = True

        def process_once(self):
            frame = np.zeros((8, 8, 3), dtype=np.uint8)
            return {
                0: ProcessedCameraFrame(0, frame, frame, 1),
            }

        def get_status(self):
            return [
                {
                    "channel_id": "0",
                    "is_running": True,
                    "is_reconnecting": False,
                    "last_frame_age_sec": 0.0,
                    "reconnect_count": 0,
                }
            ]

        def get_cross_camera_group_count(self):
            return 0

        def get_detection_error_count(self):
            return 0

        def close(self):
            self.closed = True

    runtime = FakeRuntime()
    thread = multi_cam_page_module._MultiCamThread(
        "dummy.pt",
        ["0"],
        0.25,
        enable_reid=False,
        enable_nvr=False,
        config=FakeConfig(),
        runtime_factory=lambda **_kwargs: runtime,
    )
    ready_states = []

    def stop_after_ready(state):
        ready_states.append(state)
        thread.stop()

    thread.started_ready.connect(stop_after_ready)
    thread.run()

    assert runtime.started
    assert runtime.closed
    assert ready_states[0]["ready_camera_ids"] == [0]


def test_multicam_startup_timeout_keeps_margin_over_stream_manager():
    config = SimpleNamespace(
        get=lambda key, default=None: {
            "multi_camera.startup_timeout_sec": 30.0,
            "multi_camera.startup_manager_grace_sec": 10.0,
        }.get(key, default)
    )
    runtime = SimpleNamespace(
        manager=SimpleNamespace(rtsp_startup_timeout_sec=25.0)
    )

    assert _resolve_startup_timeout(config, runtime) == 35.0


def test_multicam_thread_stopped_before_run_does_not_create_runtime():
    created = []
    thread = multi_cam_page_module._MultiCamThread(
        "dummy.pt",
        ["0"],
        0.25,
        config=SimpleNamespace(get=lambda _key, default=None: default),
        runtime_factory=lambda **_kwargs: created.append(True),
    )

    thread.stop()
    thread.run()

    assert created == []


def test_multicam_thread_propagates_default_backend_policy_selection():
    created = {}

    class FakeRuntime:
        def start(self):
            raise RuntimeError("stop after construction")

        def close(self):
            return None

    thread = multi_cam_page_module._MultiCamThread(
        None,
        ["0"],
        0.25,
        config=SimpleNamespace(
            get=lambda key, default=None: {
                "multi_camera.startup_timeout_sec": 0.001,
                "multi_camera.startup_manager_grace_sec": 0.0,
                "multi_camera.idle_wait_sec": 0.0,
                "multi_camera.stats_interval_sec": 1.0,
                "multi_camera.online_frame_age_sec": 1.0,
            }.get(key, default)
        ),
        runtime_factory=lambda **kwargs: (
            created.update(kwargs) or FakeRuntime()
        ),
    )

    thread.run()

    assert created["model_path"] is None


def test_multicam_thread_emits_only_backend_state_transitions():
    thread = multi_cam_page_module._MultiCamThread(
        None,
        ["0"],
        0.25,
        config=SimpleNamespace(get=lambda _key, default=None: default),
    )
    statuses = [
        {
            "backend": "openvino",
            "device": "cpu",
            "model_path": "assets/model_openvino",
            "admission": "emergency",
            "acceptance": "failed",
            "degraded": True,
            "policy_managed": True,
            "recovery": {"state": "scheduled"},
            "observability": {"degraded_duration_sec": 1.0},
        },
        {
            "backend": "openvino",
            "device": "cpu",
            "model_path": "assets/model_openvino",
            "admission": "emergency",
            "acceptance": "failed",
            "degraded": True,
            "policy_managed": True,
            "recovery": {"state": "scheduled"},
            "observability": {"degraded_duration_sec": 2.0},
        },
        {
            "backend": "pytorch",
            "device": "cuda:0",
            "model_path": "weights/model.pt",
            "admission": "production",
            "acceptance": "passed",
            "degraded": False,
            "policy_managed": True,
            "recovery": {"state": "recovered"},
            "observability": {"degraded_duration_sec": 0.0},
        },
    ]
    runtime = SimpleNamespace(get_backend_status=lambda: statuses.pop(0))
    emitted = []
    thread.backend_status_changed.connect(emitted.append)

    thread._update_backend_status(runtime)
    thread._update_backend_status(runtime)
    thread._update_backend_status(runtime)

    assert [item["backend"] for item in emitted] == ["openvino", "pytorch"]
    assert thread.backend_status["recovery"]["state"] == "recovered"


def test_multi_cam_page_surfaces_backend_degradation_and_recovery(
    multi_cam_page,
    monkeypatch,
):
    notifications = []
    monkeypatch.setattr(
        multi_cam_page_module,
        "_show_multi_cam_toast",
        lambda message, level, duration_name: notifications.append(
            (message, level, duration_name)
        ),
    )

    multi_cam_page._on_backend_status_changed(
        {
            "backend": "openvino",
            "device": "cpu",
            "acceptance": "failed",
            "degraded": True,
        }
    )

    assert "openvino/cpu" in multi_cam_page._backend_lbl.text()
    assert notifications[-1][1:] == ("WARN", "start")

    multi_cam_page._on_backend_status_changed(
        {
            "backend": "pytorch",
            "device": "cuda:0",
            "degraded": False,
            "recovery": {"state": "recovered"},
        }
    )

    assert "pytorch/cuda:0" in multi_cam_page._backend_lbl.text()
    assert notifications[-1][1:] == ("OK", "info")


def test_stream_status_clears_stale_camera_frame(multi_cam_page):
    image = QImage(8, 8, QImage.Format.Format_RGB888)
    image.fill(0)
    multi_cam_page._on_frame(0, image)

    multi_cam_page._apply_stream_status(
        [
            {
                "channel_id": "0",
                "is_running": True,
                "is_reconnecting": True,
                "last_frame_age_sec": 10.0,
                "error_msg": "source unavailable",
            }
        ]
    )

    assert 0 not in multi_cam_page._latest_frames
    assert "重连中" in multi_cam_page._displays[0].text()
