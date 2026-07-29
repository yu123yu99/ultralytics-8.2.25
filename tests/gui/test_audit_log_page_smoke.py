from yolov8.gui.widgets import audit_log_page as audit_log_page_module
from yolov8.gui.widgets import audit_log_page_sections as audit_sections_module
from yolov8.gui.widgets.gui_defaults import get_gui_float_default, get_gui_int_default
from yolov8.apps.alert_rule_engine import AlertRuleEngine
from yolov8.apps.nvr_clipper import NVRClipper
from yolov8.apps.audit_logger import AuditLogger


def test_audit_log_page_uses_extracted_helpers(qtbot, monkeypatch):
    monkeypatch.setattr(audit_log_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    page = audit_log_page_module.AuditLogPage()
    qtbot.addWidget(page)

    assert page is not None
    assert audit_log_page_module._QueryThread.__module__.endswith(
        "audit_log_page_helpers"
    )
    assert audit_log_page_module._SummaryCard.__module__.endswith(
        "audit_log_page_helpers"
    )
    assert audit_log_page_module._make_table.__module__.endswith(
        "audit_log_page_helpers"
    )
    assert page._setup_ui.__module__.endswith("audit_log_page_sections")
    assert page._build_storage_tab.__module__.endswith("audit_log_page_sections")
    assert page._refresh_storage_panel.__module__.endswith("audit_log_page_sections")
    assert page._nvr_timer.interval() == get_gui_int_default(
        "audit_log.nvr_refresh_interval_ms"
    )
    assert page._ret_refresh_timer.interval() == get_gui_int_default(
        "audit_log.storage_refresh_interval_ms"
    )
    assert page._ret_maxdays.value() == get_gui_int_default("audit_log.retention_max_days")
    assert page._ret_mingb.value() == get_gui_float_default("audit_log.retention_min_free_gb")
    assert page._ret_interval.value() == get_gui_float_default(
        "audit_log.retention_check_interval_h"
    )


def test_audit_log_page_retention_run_smoke(qtbot, monkeypatch):
    monkeypatch.setattr(audit_log_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(audit_sections_module._RetentionRunThread, "start", lambda self: None)
    page = audit_log_page_module.AuditLogPage()
    qtbot.addWidget(page)

    page._on_retention_run_now()

    assert page._ret_run_btn.isEnabled() is False
    assert "正在执行存储巡检" in page._ret_log.text()


def test_audit_log_page_displays_model_switch_ops_event(qtbot, monkeypatch):
    monkeypatch.setattr(audit_log_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(audit_log_page_module, "list_alert_tickets", lambda: [])
    page = audit_log_page_module.AuditLogPage()
    qtbot.addWidget(page)

    page._on_query_done(
        [
            [],
            [],
            [],
            [
                {
                    "id": 7,
                    "ts": 1_700_000_000,
                    "event_type": "runtime_model_switch",
                    "payload": (
                        '{"operation_id":"switch-007","status":"failed",'
                        '"operator":"值班员","requested_model":"weights/new.pt",'
                        '"previous_model":"weights/old.pt",'
                        '"restored_model":"weights/old.pt","error":"load failed"}'
                    ),
                    "prev_hash": "a",
                    "curr_hash": "b",
                }
            ],
            {
                "alert_count": 0,
                "frame_count": 0,
                "avg_inference_ms": 0,
                "protocol_ops": 0,
                "ops_events": 1,
            },
        ]
    )

    assert page._tbl_ops_events.rowCount() == 1
    assert page._tbl_ops_events.item(0, 3).text() == "切换失败"
    assert page._tbl_ops_events.item(0, 5).text() == "weights/new.pt"
    assert page._tbl_ops_events.item(0, 7).text() == "weights/old.pt"
    assert page._tbl_ops_events.item(0, 8).text() == "load failed"
    assert page._tbl_ops_events.item(0, 9).text() == "switch-007"


def test_audit_log_page_displays_camera_and_evidence_lifecycle(
    qtbot,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(audit_log_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    page = audit_log_page_module.AuditLogPage()
    qtbot.addWidget(page)
    clip_path = tmp_path / "clip.mp4"
    clip_path.write_bytes(b"video")

    page._fill_alerts_table(
        [
            {
                "id": 1,
                "triggered_at": 1_700_000_000,
                "camera_id": 3,
                "rule_name": "人员闯入",
                "matched_count": 1,
                "matched_classes": '["person"]',
                "actions_executed": '["log"]',
                "clip_status": "ready",
                "clip_path": str(clip_path),
            },
            {
                "id": 2,
                "triggered_at": 1_700_000_001,
                "camera_id": 4,
                "rule_name": "安全帽",
                "matched_count": 1,
                "matched_classes": '["no_helmet"]',
                "actions_executed": '["log"]',
                "clip_status": "failed",
                "clip_error": "disk full",
            },
            {
                "id": 3,
                "triggered_at": 1_700_000_002,
                "camera_id": 5,
                "rule_name": "区域滞留",
                "matched_count": 1,
                "matched_classes": '["person"]',
                "actions_executed": '["log"]',
                "clip_status": "expired",
            },
        ]
    )

    assert page._tbl_alerts.columnCount() == 12
    assert page._tbl_alerts.item(0, 2).text() == "CAM 3"
    assert page._tbl_alerts.item(0, 9).text() == "已就绪"
    assert page._tbl_alerts.cellWidget(0, 10).toolTip() == str(clip_path)
    assert page._tbl_alerts.item(1, 9).text() == "生成失败"
    assert page._tbl_alerts.item(1, 11).text() == "disk full"
    assert page._tbl_alerts.item(1, 11).toolTip() == "disk full"
    assert page._tbl_alerts.item(2, 9).text() == "已过期"


def test_audit_log_nvr_toggle_controls_clipper_and_rule_engine(qtbot, monkeypatch):
    monkeypatch.setattr(audit_log_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    calls = []

    class FakeNVR:
        clips_dir = "clips"
        buffer_size = 7
        pending_task_count = 2

        def set_enabled(self, enabled):
            calls.append(("enabled", enabled))

        def start(self):
            calls.append(("start",))

        def stop(self):
            calls.append(("stop",))
            return True

    class FakeEngine:
        def enable_nvr(self, enabled):
            calls.append(("engine", enabled))

    nvr = FakeNVR()
    engine = FakeEngine()
    passed_configs = []
    monkeypatch.setattr(
        NVRClipper,
        "instance_from_config",
        classmethod(lambda _cls, cfg: passed_configs.append(cfg) or nvr),
    )
    monkeypatch.setattr(
        NVRClipper,
        "existing_instance",
        classmethod(lambda _cls: nvr),
    )
    monkeypatch.setattr(
        AlertRuleEngine,
        "instance",
        classmethod(lambda _cls, **_kwargs: engine),
    )

    page = audit_log_page_module.AuditLogPage()
    qtbot.addWidget(page)
    page._on_nvr_toggle(True)
    page._refresh_nvr_stats()
    assert page._nvr_buf_lbl.text() == "缓冲帧数: 7 | 待处理切片: 2"
    page._on_nvr_toggle(False)

    assert len(passed_configs) == 1
    assert calls == [
        ("enabled", True),
        ("start",),
        ("engine", True),
        ("engine", False),
        ("enabled", False),
        ("stop",),
    ]


def test_audit_log_page_displays_delivery_failures(qtbot, monkeypatch):
    monkeypatch.setattr(audit_log_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)

    class FakeAudit:
        def get_delivery_stats(self):
            return {
                "running": True,
                "queue_depth": 3,
                "retry_attempts": 2,
                "failed_records": 1,
                "dropped_records": 4,
                "writer_error": None,
            }

    monkeypatch.setattr(
        AuditLogger,
        "existing_instance",
        classmethod(lambda _cls: FakeAudit()),
    )
    page = audit_log_page_module.AuditLogPage()
    qtbot.addWidget(page)

    page._refresh_nvr_stats()

    assert page._audit_delivery_lbl.text() == (
        "审计写入: 运行中 | 待处理: 3 | 重试: 2 | 失败: 1 | 丢弃: 4"
    )
    assert page._audit_delivery_lbl.objectName() == "StatusErrorLabel"


def test_audit_log_page_exports_review_report(qtbot, monkeypatch):
    monkeypatch.setattr(audit_log_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    exported = []
    messages = []

    class _Report:
        event_count = 2
        markdown_path = "runs/reports/production_review/report.md"

    monkeypatch.setattr(
        audit_log_page_module,
        "export_production_review_report",
        lambda start, end, protocol=None: exported.append((start, end, protocol)) or _Report(),
    )
    monkeypatch.setattr(
        audit_log_page_module.QMessageBox,
        "information",
        staticmethod(lambda *args, **kwargs: messages.append(args)),
    )

    page = audit_log_page_module.AuditLogPage()
    qtbot.addWidget(page)

    page._on_export_review_report()

    assert exported
    assert "复盘报告已导出" in page._status_lbl.text()
    assert messages


def test_audit_log_page_ticket_flow_smoke(qtbot, monkeypatch):
    monkeypatch.setattr(audit_log_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    created = []
    updated = []

    class _Ticket:
        def __init__(self, ticket_id, status="待处理", is_false_positive=False):
            self.ticket_id = ticket_id
            self.alert_id = "A-1"
            self.status = status
            self.severity = "高"
            self.assignee = ""
            self.is_false_positive = is_false_positive
            self.updated_at = "2026-04-21 10:00:00"
            self.note = ""

    tickets = [_Ticket("ticket_1")]

    monkeypatch.setattr(
        audit_log_page_module,
        "create_alert_ticket",
        lambda alert_row: created.append(alert_row) or tickets[0],
    )
    monkeypatch.setattr(audit_log_page_module, "list_alert_tickets", lambda: tickets)
    monkeypatch.setattr(
        audit_log_page_module,
        "build_alert_ticket_summary",
        lambda ticket: f"工单摘要：{ticket.ticket_id} / {ticket.status}",
    )

    def _fake_update(ticket_id, **kwargs):
        updated.append((ticket_id, kwargs))
        status = kwargs.get("status", tickets[0].status)
        is_false_positive = kwargs.get("is_false_positive", tickets[0].is_false_positive)
        tickets[0] = _Ticket(ticket_id, status=status, is_false_positive=is_false_positive)
        return tickets[0]

    monkeypatch.setattr(audit_log_page_module, "update_alert_ticket", _fake_update)

    page = audit_log_page_module.AuditLogPage()
    qtbot.addWidget(page)
    page._alert_rows = [{"id": 1, "rule_name": "人员闯入", "matched_count": 2}]
    page._tbl_alerts.setRowCount(1)
    page._tbl_alerts.setItem(0, 0, audit_log_page_module.QTableWidgetItem("1"))
    page._tbl_alerts.selectRow(0)

    page._on_create_ticket_from_alert()

    assert created and created[0]["id"] == 1
    assert page._tbl_tickets.rowCount() == 1

    page._tbl_tickets.selectRow(0)
    page._on_mark_ticket_resolved()
    assert updated[-1][1]["status"] == "已处理"

    page._tbl_tickets.selectRow(0)
    page._on_mark_ticket_false_positive()
    assert updated[-1][1]["status"] == "误报关闭"
