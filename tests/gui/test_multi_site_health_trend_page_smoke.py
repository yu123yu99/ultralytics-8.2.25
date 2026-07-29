from types import SimpleNamespace

from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets import multi_site_health_trend_page as page_module
from yolov8.gui.widgets.nav_bar import NavBar


def _trend_bundle(tmp_path, **kwargs):
    return SimpleNamespace(
        report_id=kwargs.get("report_id", "health_001"),
        generated_at=kwargs.get("generated_at", "2026-04-22 10:00:00"),
        period_days=kwargs.get("period_days", 7),
        site_filter=kwargs.get("site_filter", ""),
        point_count=kwargs.get("point_count", 1),
        markdown_path=str(kwargs.get("markdown_path", tmp_path / "health.md")),
        json_path=str(kwargs.get("json_path", tmp_path / "health.json")),
        predictions=kwargs.get("predictions", []),
        points=kwargs.get(
            "points",
            [
                SimpleNamespace(
                    date_label="2026-04-22",
                    site_name="site-a",
                    group_name="group-a",
                    risk_score=18.0,
                    risk_level="低",
                    open_ticket_total=0,
                    alert_total=1,
                    latest_stability_status="稳定",
                )
            ],
        ),
    )


def test_multi_site_health_trend_page_refreshes_report_and_runs_followups(qtbot, monkeypatch, tmp_path):
    notifications = []
    capture_calls = []
    followup_calls = []
    followup_event = SimpleNamespace(
        site_name="一号站点",
        status="已生成预防性巡检任务",
        inspection_task_id="inspect_001",
        notification_sent=True,
    )
    monkeypatch.setattr(
        page_module,
        "list_multi_site_registry_sites",
        lambda **kwargs: [
            SimpleNamespace(site_id="site_a", site_name="一号站点", group_name="华东", enabled=True),
            SimpleNamespace(site_id="site_b", site_name="二号站点", group_name="华南", enabled=True),
        ],
    )
    monkeypatch.setattr(page_module, "list_multi_site_registry_groups", lambda **kwargs: ["华东", "华南"])

    def _capture(**kwargs):
        capture_calls.append(kwargs)
        return [SimpleNamespace(site_id="site_a"), SimpleNamespace(site_id="site_b")]

    monkeypatch.setattr(page_module, "record_multi_site_health_snapshot", _capture)
    monkeypatch.setattr(
        page_module,
        "generate_multi_site_health_trend_report",
        lambda **kwargs: SimpleNamespace(
            report_id="health_001",
            generated_at="2026-04-22 10:00:00",
            period_days=kwargs.get("period_days", 7),
            site_filter=kwargs.get("site_id", ""),
            point_count=2,
            markdown_path="runs/ops_center/multi_site_health_trends/health.md",
            json_path="runs/ops_center/multi_site_health_trends/health.json",
            predictions=[
                {
                    "site_name": "一号站点",
                    "group_name": "华东",
                    "predicted_risk_score": 78.0,
                    "risk_level": "高",
                    "risk_delta": 18.0,
                    "warnings": ["可能出现掉线或 FPS 下降"],
                    "suggestions": ["建议提前安排巡检。"],
                }
            ],
            points=[
                SimpleNamespace(date_label="2026-04-21", site_name="一号站点", group_name="华东", risk_score=12.0, risk_level="低", open_ticket_total=1, alert_total=2, latest_stability_status="稳定"),
                SimpleNamespace(date_label="2026-04-22", site_name="一号站点", group_name="华东", risk_score=18.0, risk_level="低", open_ticket_total=0, alert_total=1, latest_stability_status="稳定"),
            ],
        ),
    )
    monkeypatch.setattr(
        page_module,
        "run_multi_site_health_prediction_followups",
        lambda **kwargs: followup_calls.append(kwargs) or [followup_event],
    )
    monkeypatch.setattr(page_module, "list_multi_site_health_prediction_followups", lambda **kwargs: [followup_event])
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.MultiSiteHealthTrendPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._trend_table.rowCount() == 2
    assert page._prediction_table.rowCount() == 1
    assert "一号站点" in page._detail_text.toPlainText()
    assert "通知已送达" in page._detail_text.toPlainText()
    assert followup_calls

    page._run_prediction_followups()
    assert page._status_lbl.text().startswith("健康预测自动联动已执行")

    page._period_combo.setCurrentIndex(page._period_combo.findData(30))
    page._capture_snapshot()

    assert capture_calls
    assert notifications[-1][0].startswith("已记录多站点健康快照")


def test_multi_site_health_trend_page_registered_in_navigation_and_layout(qtbot):
    nav = NavBar()
    qtbot.addWidget(nav)
    assert "multi_site_ops_center" in nav._buttons
    assert "multi_site_health" not in nav._buttons

    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)
    assert "multi_site_health" not in manager._lazy_registry
    assert "multi_site_ops_center" in manager._lazy_registry
    assert manager._resolve_page_alias("multi_site_health") == (
        "multi_site_ops_center",
        {"multi_site_tab": "multi_site_health"},
    )


def test_multi_site_health_trend_page_support_matrix_visible(qtbot, monkeypatch, tmp_path):
    followup_event = SimpleNamespace(
        site_name="site-a",
        status="已生成预防性巡检任务",
        inspection_task_id="inspect_001",
        notification_sent=True,
    )
    monkeypatch.setattr(
        page_module,
        "list_multi_site_registry_sites",
        lambda **kwargs: [SimpleNamespace(site_id="site_a", site_name="site-a", group_name="group-a", enabled=True)],
    )
    monkeypatch.setattr(page_module, "list_multi_site_registry_groups", lambda **kwargs: ["group-a"])
    monkeypatch.setattr(page_module, "record_multi_site_health_snapshot", lambda **kwargs: [])
    monkeypatch.setattr(
        page_module,
        "generate_multi_site_health_trend_report",
        lambda **kwargs: SimpleNamespace(
            report_id="health_001",
            generated_at="2026-04-22 10:00:00",
            period_days=kwargs.get("period_days", 7),
            site_filter=kwargs.get("site_id", ""),
            point_count=1,
            markdown_path=str(tmp_path / "health.md"),
            json_path=str(tmp_path / "health.json"),
            predictions=[],
            points=[
                SimpleNamespace(
                    date_label="2026-04-22",
                    site_name="site-a",
                    group_name="group-a",
                    risk_score=18.0,
                    risk_level="低",
                    open_ticket_total=0,
                    alert_total=1,
                    latest_stability_status="稳定",
                )
            ],
        ),
    )
    monkeypatch.setattr(page_module, "run_multi_site_health_prediction_followups", lambda **kwargs: [followup_event])
    monkeypatch.setattr(page_module, "list_multi_site_health_prediction_followups", lambda **kwargs: [followup_event])

    page = page_module.MultiSiteHealthTrendPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._support_table.rowCount() > 0
    assert page._support_summary_lbl.text()
    assert page._support_table.item(0, 0).text()


def test_multi_site_health_trend_page_refresh_failure_reports_error(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(
        page_module,
        "list_multi_site_registry_sites",
        lambda **kwargs: (_ for _ in ()).throw(OSError("health registry locked")),
    )
    monkeypatch.setattr(page_module, "list_multi_site_registry_groups", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "generate_multi_site_health_trend_report", lambda **kwargs: _trend_bundle(tmp_path))
    monkeypatch.setattr(page_module, "run_multi_site_health_prediction_followups", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_multi_site_health_prediction_followups", lambda **kwargs: [])

    page = page_module.MultiSiteHealthTrendPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert "health registry locked" in page._status_lbl.text()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert page._group_combo.signalsBlocked() is False
    assert page._site_combo.signalsBlocked() is False
    assert page._trend_table.rowCount() == 0
    assert page._prediction_table.rowCount() == 0
    assert "health registry locked" in page._detail_text.toPlainText()


def test_multi_site_health_trend_page_capture_failure_reports_error(qtbot, monkeypatch, tmp_path):
    notifications = []
    monkeypatch.setattr(
        page_module,
        "list_multi_site_registry_sites",
        lambda **kwargs: [SimpleNamespace(site_id="site_a", site_name="site-a", group_name="group-a", enabled=True)],
    )
    monkeypatch.setattr(page_module, "list_multi_site_registry_groups", lambda **kwargs: ["group-a"])
    monkeypatch.setattr(page_module, "generate_multi_site_health_trend_report", lambda **kwargs: _trend_bundle(tmp_path))
    monkeypatch.setattr(page_module, "run_multi_site_health_prediction_followups", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_multi_site_health_prediction_followups", lambda **kwargs: [])
    monkeypatch.setattr(
        page_module,
        "record_multi_site_health_snapshot",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("snapshot writer locked")),
    )
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.MultiSiteHealthTrendPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._capture_snapshot()

    assert "snapshot writer locked" in page._status_lbl.text()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert notifications[-1][1] == "ERROR"
    assert "snapshot writer locked" in notifications[-1][0]


def test_multi_site_health_trend_page_open_failure_reports_error(qtbot, monkeypatch, tmp_path):
    notifications = []
    report_path = tmp_path / "health.md"
    report_path.write_text("# health", encoding="utf-8")
    monkeypatch.setattr(
        page_module,
        "list_multi_site_registry_sites",
        lambda **kwargs: [SimpleNamespace(site_id="site_a", site_name="site-a", group_name="group-a", enabled=True)],
    )
    monkeypatch.setattr(page_module, "list_multi_site_registry_groups", lambda **kwargs: ["group-a"])
    monkeypatch.setattr(
        page_module,
        "generate_multi_site_health_trend_report",
        lambda **kwargs: _trend_bundle(tmp_path, markdown_path=report_path),
    )
    monkeypatch.setattr(page_module, "run_multi_site_health_prediction_followups", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_multi_site_health_prediction_followups", lambda **kwargs: [])
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    monkeypatch.setattr(page_module.QDesktopServices, "openUrl", staticmethod(lambda url: False))

    page = page_module.MultiSiteHealthTrendPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._open_last_report()

    assert "打开趋势报告失败" in page._status_lbl.text()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert notifications[-1][1] == "ERROR"
    assert "打开趋势报告失败" in notifications[-1][0]
