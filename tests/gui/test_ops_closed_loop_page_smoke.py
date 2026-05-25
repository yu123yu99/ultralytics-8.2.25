from types import SimpleNamespace

from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets import ops_closed_loop_page as page_module
from yolov8.gui.widgets.nav_bar import NavBar


def _patch_empty_records(monkeypatch):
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
    monkeypatch.setattr(page_module, "list_remote_assistance_advices", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_remote_advice_sla_events", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_multi_site_ops_overview", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_production_duty_daily_reports", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_center_storage_tiering_records", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_ops_center_storage_restore_records", lambda **kwargs: [])


def test_ops_closed_loop_page_refreshes_records(qtbot, monkeypatch):
    monkeypatch.setattr(
        page_module,
        "build_ops_closed_loop_timeline",
        lambda **kwargs: [
            SimpleNamespace(event_type="运行守护", occurred_at="2026-04-21 18:40:00", status="高", title="线程过多", reference="ticket_guard", summary="运行守护发现线程数达到 120"),
            SimpleNamespace(event_type="三方分析", occurred_at="2026-04-21 18:41:00", status="已生成", title="上线后整体变好。", reference="report.md", summary=""),
            SimpleNamespace(event_type="现场巡检", occurred_at="2026-04-21 18:42:00", status="有提醒", title="交付前检查清单", reference="task.md", summary=""),
            SimpleNamespace(event_type="多站点批量任务", occurred_at="2026-04-21 18:43:00", status="已完成", title="validate", reference="batch.md", summary=""),
            SimpleNamespace(event_type="诊断包", occurred_at="2026-04-21 18:44:00", status="已生成", title="离线诊断包", reference="pkg.zip", summary=""),
        ],
    )
    monkeypatch.setattr(page_module, "list_runtime_guard_alert_events", lambda **kwargs: [SimpleNamespace(created_at="2026-04-21 18:40:00", summary="运行守护发现线程数达到 120", ticket_id="ticket_guard", details="线程阈值 80")])
    monkeypatch.setattr(page_module, "list_ops_correlation_reports", lambda **kwargs: [SimpleNamespace(generated_at="2026-04-21 18:41:00", verdict="上线后整体变好。", markdown_path="runs/ops_center/correlation_reports/report.md")])
    monkeypatch.setattr(page_module, "list_field_inspection_tasks", lambda **kwargs: [SimpleNamespace(created_at="2026-04-21 18:42:00", status="有提醒", report_path="runs/ops_center/field_inspection_tasks/task.md")])
    monkeypatch.setattr(page_module, "list_log_anomaly_reports", lambda **kwargs: [SimpleNamespace(generated_at="2026-04-21 18:43:00", source_count=1, total_lines=20, markdown_path="runs/ops_center/log_anomaly_reports/log.md")])
    monkeypatch.setattr(page_module, "list_offline_diagnostic_packages", lambda **kwargs: [SimpleNamespace(created_at="2026-04-21 18:44:00", issue_count=2, redaction_count=6, zip_path="runs/ops_center/offline_diagnostic_packages/pkg.zip")])
    monkeypatch.setattr(page_module, "list_protected_diagnostic_packages", lambda **kwargs: [SimpleNamespace(created_at="2026-04-21 18:44:30", packaging_format="7z AES-256", access_code_hint="访问码末尾：EFGH", protected_path="runs/ops_center/offline_diagnostic_packages/pkg.7z")])
    monkeypatch.setattr(page_module, "list_model_release_observations", lambda **kwargs: [SimpleNamespace(verdict="上线后表现稳定，可考虑标记为稳定版本。")])
    monkeypatch.setattr(
        page_module,
        "list_model_rollback_approvals",
        lambda **kwargs: [
            SimpleNamespace(
                approval_id="rollback_001",
                status="待二审",
                window_label="2 小时",
                source_model_path="yolov8/weights/site_best.pt",
                rollback_target_model="yolov8/weights/previous.pt",
                reason="上线后 FPS 明显下降",
                current_approvers=["审批人A"],
                required_approvers=2,
                expires_at="2026-04-21 20:00:00",
            )
        ],
    )
    monkeypatch.setattr(page_module, "list_model_release_risk_assessments", lambda **kwargs: [SimpleNamespace(risk_score=28.0, risk_level="低", report_path="risk.md")])
    monkeypatch.setattr(
        page_module,
        "list_remote_assistance_advices",
        lambda **kwargs: [
            SimpleNamespace(
                suggestion_count=3,
                ticket_ids=["ticket_1"],
                ticket_template_name="远程诊断处置模板",
                suggested_assignee="现场负责人",
                sla_hours=24,
                sla_due_at="2026-04-22 18:00:00",
            )
        ],
    )
    monkeypatch.setattr(page_module, "list_multi_site_ops_overview", lambda **kwargs: [SimpleNamespace(site_name="一号站点", risk_level="中", risk_score=42.0)])
    monkeypatch.setattr(page_module, "list_production_duty_daily_reports", lambda **kwargs: [SimpleNamespace(report_date="2026-04-21")])

    page = page_module.OpsClosedLoopPage()
    qtbot.addWidget(page)

    assert page._guard_card.value_label.text() == "1"
    assert page._correlation_card.detail_label.text() == "上线后整体变好。"
    assert page._record_table.rowCount() == 5
    assert page._timeline_card.value_label.text() == "5"
    assert page._diagnostic_card.detail_label.text().startswith("脱敏 6 次")
    assert page._protected_card.detail_label.text().startswith("7z AES-256")
    assert "待审批回滚建议" in page._detail_text.toPlainText()
    assert "远程协助工单映射" in page._detail_text.toPlainText()
    assert page._risk_card.value_label.text() == "28.0"
    assert page._multi_site_card.detail_label.text().startswith("一号站点")
    assert page._status_lbl.text() == "运维闭环记录已刷新。"


def test_ops_closed_loop_page_actions_emit_chinese_toasts(qtbot, monkeypatch):
    _patch_empty_records(monkeypatch)
    notifications = []
    text_answers = iter(
        [
            ("审批人A", True),
            ("同意进入二审", True),
            ("审批人B", True),
            ("现场风险可控，暂不回滚", True),
        ]
    )
    monkeypatch.setattr(page_module.QInputDialog, "getText", staticmethod(lambda *args, **kwargs: next(text_answers)))
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    monkeypatch.setattr(page_module, "build_model_data_runtime_correlation_report", lambda **kwargs: SimpleNamespace(markdown_path="report.md", verdict="上线后整体变好。"))
    monkeypatch.setattr(page_module, "run_field_inspection_template", lambda *args, **kwargs: SimpleNamespace(report_path="task.md", template_name="交付前检查清单", status="已通过"))
    monkeypatch.setattr(page_module, "classify_log_anomalies", lambda **kwargs: SimpleNamespace(markdown_path="log.md", total_lines=12))
    monkeypatch.setattr(page_module, "create_offline_diagnostic_package", lambda **kwargs: SimpleNamespace(zip_path="diagnostic.zip"))
    monkeypatch.setattr(page_module, "create_sanitized_diagnostic_package", lambda **kwargs: SimpleNamespace(zip_path="sanitized.zip", redaction_count=9))
    monkeypatch.setattr(page_module, "create_encrypted_diagnostic_package", lambda **kwargs: SimpleNamespace(protected_path="protected.diagpkg", access_code="ABCD-2345-EFGH"))
    monkeypatch.setattr(page_module, "create_professional_encrypted_diagnostic_package", lambda **kwargs: SimpleNamespace(protected_path="protected.7z", access_code="ABCD-2345-EFGH", checksum_sha256="1234567890abcdef"))
    monkeypatch.setattr(page_module, "evaluate_model_release_observation_windows", lambda **kwargs: [SimpleNamespace(report_path="observe.md")])
    monkeypatch.setattr(page_module, "approve_model_rollback_approval", lambda **kwargs: SimpleNamespace(report_path="rollback.md", rollback_target_model="yolov8/weights/previous.pt", status="待二审", current_approvers=["审批人A"], required_approvers=2))
    monkeypatch.setattr(page_module, "reject_model_rollback_approval", lambda **kwargs: SimpleNamespace(report_path="reject.md", rejection_reason="现场风险可控，暂不回滚"))
    monkeypatch.setattr(page_module, "export_model_rollback_audit_report", lambda **kwargs: SimpleNamespace(markdown_path="audit.md", approval_count=2))
    monkeypatch.setattr(page_module, "assess_model_release_risk", lambda **kwargs: SimpleNamespace(report_path="risk.md", risk_level="低", risk_score=28.0))
    monkeypatch.setattr(page_module.QFileDialog, "getOpenFileName", staticmethod(lambda *args, **kwargs: ("remote_advice.zip", "")))
    monkeypatch.setattr(page_module, "import_remote_assistance_advice", lambda *args, **kwargs: SimpleNamespace(report_path="advice.md", suggestion_count=2, suggested_assignee="现场负责人"))
    monkeypatch.setattr(page_module, "map_remote_advice_to_ticket_template", lambda **kwargs: SimpleNamespace(report_path="mapping.md", ticket_template_name="远程诊断处置模板", sla_hours=24))
    monkeypatch.setattr(page_module, "create_tickets_from_remote_advice", lambda **kwargs: [SimpleNamespace(ticket_id="ticket_1"), SimpleNamespace(ticket_id="ticket_2")])
    monkeypatch.setattr(page_module, "build_multi_site_ops_overview", lambda **kwargs: [SimpleNamespace(site_name="一号站点")])
    monkeypatch.setattr(page_module, "generate_production_duty_daily_report", lambda **kwargs: SimpleNamespace(markdown_path="duty.md", report_date="2026-04-21"))

    page = page_module.OpsClosedLoopPage()
    qtbot.addWidget(page)
    page._generate_correlation()
    page._run_template()
    page._classify_logs()
    page._create_diagnostic_package()
    page._create_sanitized_package()
    page._create_encrypted_package()
    page._create_professional_package()
    page._evaluate_release_observation()
    page._execute_rollback_approval()
    page._reject_rollback_approval()
    page._export_rollback_audit()
    page._assess_release_risk()
    page._import_remote_advice()
    page._map_remote_advice_to_template()
    page._convert_remote_advice_to_tickets()
    page._refresh_multi_site_overview()
    page._generate_duty_report()

    assert notifications[0][0].startswith("三方关联分析已生成")
    assert notifications[1][0].startswith("交付前检查清单已完成")
    assert notifications[2][0].startswith("日志异常归类已完成")
    assert notifications[3][0].startswith("离线诊断包已生成")
    assert notifications[4][0].startswith("脱敏诊断包已生成")
    assert notifications[5][0].startswith("访问码诊断包已生成")
    assert notifications[6][0].startswith("专业加密诊断包已生成")
    assert notifications[7][0].startswith("上线观察窗口已评估")
    assert notifications[8][0].startswith("回滚审批已提交")
    assert notifications[9][0].startswith("回滚审批已驳回")
    assert notifications[10][0].startswith("回滚审批审计已导出")
    assert notifications[11][0].startswith("模型发布风险评分已生成")
    assert notifications[12][0].startswith("远程协助建议已导入")
    assert notifications[13][0].startswith("已映射工单模板")
    assert notifications[14][0].startswith("远程建议已转工单")
    assert notifications[15][0].startswith("多站点运维总览已刷新")
    assert notifications[16][0].startswith("生产值班日报已生成")


def test_ops_closed_loop_page_support_matrix_visible(qtbot, monkeypatch):
    _patch_empty_records(monkeypatch)
    page = page_module.OpsClosedLoopPage()
    qtbot.addWidget(page)

    assert page._support_table.rowCount() > 0
    assert page._support_summary_lbl.text()
    assert page._support_table.item(0, 0).text()


def test_ops_closed_loop_page_registered_in_navigation_and_layout(qtbot):
    nav = NavBar()
    qtbot.addWidget(nav)
    assert "ops_governance_hub" in nav._buttons
    assert "ops_closed_loop" not in nav._buttons

    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)
    assert "ops_closed_loop" not in manager._lazy_registry
    assert "ops_governance_hub" in manager._lazy_registry
    assert manager._resolve_page_alias("ops_closed_loop") == (
        "ops_governance_hub",
        {"ops_governance_tab": "ops_closed_loop"},
    )
