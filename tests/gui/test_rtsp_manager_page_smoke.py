from types import SimpleNamespace

from PySide6.QtWidgets import QDialog

from yolov8.gui.widgets import rtsp_manager_page as rtsp_manager_page_module
from yolov8.gui.widgets.gui_defaults import (
    get_gui_bool_default,
    get_gui_float_default,
    get_gui_int_default,
)


def test_rtsp_manager_page_uses_extracted_helpers_and_sections(qtbot, monkeypatch):
    monkeypatch.setattr(
        rtsp_manager_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None
    )
    page = rtsp_manager_page_module.RTSPManagerPage()
    qtbot.addWidget(page)

    assert page is not None
    assert rtsp_manager_page_module._AddChannelDialog.__module__.endswith(
        "rtsp_manager_page_helpers"
    )
    assert rtsp_manager_page_module._StreamView.__module__.endswith(
        "rtsp_manager_page_helpers"
    )
    assert page._setup_ui.__module__.endswith("rtsp_manager_page_sections")
    assert page._make_header.__module__.endswith("rtsp_manager_page_sections")
    assert page._make_control_area.__module__.endswith(
        "rtsp_manager_page_sections"
    )
    assert page._refresh_timer.interval() == get_gui_int_default("rtsp_manager.frame_refresh_interval_ms")
    assert page._status_timer.interval() == get_gui_int_default("rtsp_manager.status_refresh_interval_ms")
    assert page._policy_conf_spin.value() == get_gui_float_default("rtsp_manager.policy_conf")
    assert page._policy_enabled_chk.isChecked() is get_gui_bool_default("rtsp_manager.policy_enabled")


def test_rtsp_manager_page_refreshes_table_and_preview_grid(qtbot, monkeypatch):
    monkeypatch.setattr(
        rtsp_manager_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None
    )
    page = rtsp_manager_page_module.RTSPManagerPage()
    qtbot.addWidget(page)

    class _FakeManager:
        def get_all_channels(self):
            return {
                "cam_a": SimpleNamespace(channel_id="cam_a", label="Gate A"),
                "cam_b": SimpleNamespace(channel_id="cam_b", label="Gate B"),
            }

        def get_status(self):
            return [
                {
                    "channel_id": "cam_a",
                    "label": "Gate A",
                    "source": "rtsp://a",
                    "is_running": True,
                    "is_reconnecting": False,
                    "actual_fps": 12.3,
                    "drop_count": 1,
                    "reconnect_count": 0,
                    "retry_in_sec": 0,
                },
                {
                    "channel_id": "cam_b",
                    "label": "Gate B",
                    "source": "rtsp://b",
                    "is_running": False,
                    "is_reconnecting": True,
                    "actual_fps": 0.0,
                    "drop_count": 4,
                    "reconnect_count": 2,
                    "retry_in_sec": 5,
                },
            ]

        def get_frame(self, _channel_id):
            return None

    page._manager = _FakeManager()

    page._rebuild_preview_grid()
    page._refresh_status_table()

    assert set(page._stream_views.keys()) == {"cam_a", "cam_b"}
    assert page._status_table.rowCount() == 2
    assert page._status_table.item(0, 0).text() == "cam_a"
    assert "重连中" in page._status_table.item(1, 3).text()


def test_rtsp_manager_page_reports_add_channel_failure(qtbot, monkeypatch):
    monkeypatch.setattr(
        rtsp_manager_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None
    )

    class _Dialog:
        def __init__(self, parent=None):
            self.parent = parent

        def exec(self):
            return QDialog.DialogCode.Accepted

        def get_params(self):
            return {"channel_id": "duplicate", "source": "rtsp://camera"}

    class _Manager:
        def add_stream(self, **_params):
            raise ValueError("通道 ID 已存在: duplicate")

    monkeypatch.setattr(rtsp_manager_page_module, "_AddChannelDialog", _Dialog)
    page = rtsp_manager_page_module.RTSPManagerPage()
    qtbot.addWidget(page)
    page._manager = _Manager()

    page._on_add_channel()

    assert "添加通道失败" in page._status.text()
    assert "duplicate" in page._status.text()


def test_rtsp_manager_page_can_save_camera_policy(qtbot, monkeypatch):
    monkeypatch.setattr(
        rtsp_manager_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None
    )

    saved = []

    class _Policy:
        def __init__(self, camera_id, camera_label, source="", model_path="", confidence=0.25, roi="", alert_rule="", enabled=True):
            self.camera_id = camera_id
            self.camera_label = camera_label
            self.source = source
            self.model_path = model_path
            self.confidence = confidence
            self.roi = roi
            self.alert_rule = alert_rule
            self.enabled = enabled
            self.updated_at = "2026-04-21 11:00:00"

    monkeypatch.setattr(rtsp_manager_page_module, "get_camera_inference_policy", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        rtsp_manager_page_module,
        "build_camera_policy_summary",
        lambda policy: f"策略摘要：{policy.camera_label} / {policy.model_path} / {policy.alert_rule}",
    )
    monkeypatch.setattr(
        rtsp_manager_page_module,
        "save_camera_inference_policy",
        lambda *args, **kwargs: saved.append((args, kwargs))
        or _Policy(args[0], args[1], **kwargs),
    )
    monkeypatch.setattr(
        rtsp_manager_page_module,
        "run_operation_gate_check",
        lambda *args, **kwargs: SimpleNamespace(allowed=True, issues=[], suggestions=[], report_path="runs/gate.md"),
    )

    page = rtsp_manager_page_module.RTSPManagerPage()
    qtbot.addWidget(page)
    page._status_table.setRowCount(1)
    for column, value in enumerate(("cam_a", "Gate A", "rtsp://a", "在线", "12.3", "0", "0", "-")):
        page._status_table.setItem(0, column, rtsp_manager_page_module.QTableWidgetItem(value))
    page._status_table.selectRow(0)

    page._policy_model_edit.setText("yolov8/weights/helmet_best.pt")
    page._policy_conf_spin.setValue(0.35)
    page._policy_roi_edit.setText("0,0,1280,720")
    page._policy_alert_rule_edit.setText("未佩戴安全帽")
    page._policy_enabled_chk.setChecked(True)

    page._on_save_camera_policy()

    assert saved
    assert saved[-1][0][:2] == ("cam_a", "Gate A")
    assert saved[-1][1]["confidence"] == 0.35
    assert "helmet_best.pt" in page._policy_summary_lbl.text()


def test_rtsp_manager_page_blocks_policy_enable_when_gate_fails(qtbot, monkeypatch):
    monkeypatch.setattr(
        rtsp_manager_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(rtsp_manager_page_module, "get_camera_inference_policy", lambda *_args, **_kwargs: None)
    saved = []
    monkeypatch.setattr(
        rtsp_manager_page_module,
        "save_camera_inference_policy",
        lambda *args, **kwargs: saved.append((args, kwargs)),
    )
    monkeypatch.setattr(
        rtsp_manager_page_module,
        "run_operation_gate_check",
        lambda *args, **kwargs: SimpleNamespace(
            allowed=False,
            issues=["启用摄像头前必须配置视频源地址。"],
            suggestions=["请先填写 RTSP 地址"],
            report_path="runs/ops_center/gate/camera_enable.md",
        ),
    )

    page = rtsp_manager_page_module.RTSPManagerPage()
    qtbot.addWidget(page)
    page._status_table.setRowCount(1)
    for column, value in enumerate(("cam_a", "Gate A", "", "离线", "0.0", "0", "0", "-")):
        page._status_table.setItem(0, column, rtsp_manager_page_module.QTableWidgetItem(value))
    page._status_table.selectRow(0)
    page._policy_enabled_chk.setChecked(True)
    page._on_save_camera_policy()

    assert not saved
    assert "摄像头启用门禁未通过" in page._policy_summary_lbl.text()
    assert "门禁未通过" in page._status.text()
