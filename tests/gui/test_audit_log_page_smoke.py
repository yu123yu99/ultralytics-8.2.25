from yolov8.gui.widgets import audit_log_page as audit_log_page_module
from yolov8.gui.widgets import audit_log_page_sections as audit_sections_module
from yolov8.gui.widgets.gui_defaults import get_gui_float_default, get_gui_int_default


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
