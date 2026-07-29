from types import SimpleNamespace

from yolov8.gui.widgets import ops_closed_loop_page as page_module


def test_ops_closed_loop_page_shows_sla_card_and_followup_action(qtbot, monkeypatch, tmp_path):
    notifications = []
    state = {
        "events": [
            SimpleNamespace(
                event_id="sla_001",
                created_at="2026-04-22 09:30:00",
                advice_id="advice_001",
                ticket_id="ticket_001",
                event_type="SLA提醒",
                status="提醒中",
                assignee="值班长",
                due_at="2026-04-22 10:00:00",
                summary="工单 ticket_001 即将超时",
                report_path=str(tmp_path / "sla_001.md"),
                notification_dispatch_accepted=True,
                notification_pending=True,
            )
        ]
    }

    monkeypatch.setattr(page_module, "build_ops_closed_loop_timeline", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_runtime_guard_alert_events", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_correlation_reports", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_field_inspection_tasks", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_log_anomaly_reports", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_offline_diagnostic_packages", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_protected_diagnostic_packages", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_model_rollback_approvals", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_model_release_observations", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_model_release_risk_assessments", lambda **kwargs: [])
    monkeypatch.setattr(
        page_module,
        "list_remote_assistance_advices",
        lambda **kwargs: [
            SimpleNamespace(
                suggestion_count=2,
                ticket_ids=["ticket_001"],
                ticket_template_name="远程诊断处置模板",
                suggested_assignee="值班长",
                sla_hours=24,
                sla_due_at="2026-04-22 10:00:00",
            )
        ],
    )
    monkeypatch.setattr(page_module, "list_remote_advice_sla_events", lambda **kwargs: list(state["events"]))
    monkeypatch.setattr(page_module, "list_multi_site_ops_overview", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_production_duty_daily_reports", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "run_due_model_release_observation_checks", lambda **kwargs: [])

    def _run_sla(**kwargs):
        state["events"] = [
            SimpleNamespace(
                event_id="sla_002",
                created_at="2026-04-22 10:05:00",
                advice_id="advice_001",
                ticket_id="ticket_001",
                event_type="逾期升级",
                status="已逾期升级",
                assignee="值班长",
                due_at="2026-04-22 10:00:00",
                summary="工单 ticket_001 已逾期升级",
                report_path=str(tmp_path / "sla_002.md"),
            )
        ]
        return list(state["events"])

    monkeypatch.setattr(page_module, "run_remote_advice_sla_followups", _run_sla)
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.OpsClosedLoopPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._sla_card.value_label.text() == "1"
    assert "最近一次 SLA 联动" in page._detail_text.toPlainText()
    assert "消息推送：发送中" in page._detail_text.toPlainText()

    page._run_sla_followups()

    assert page._last_open_path.endswith("sla_002.md")
    assert notifications[-1][0].startswith("SLA 联动已执行")
