from types import SimpleNamespace

from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets import ops_periodic_report_center_page as page_module
from yolov8.gui.widgets.nav_bar import NavBar


def _report(period_type="weekly"):
    return SimpleNamespace(
        report_id="digest_001",
        generated_at="2026-04-22 10:00:00",
        period_type=period_type,
        period_label="2026-04-16 至 2026-04-22",
        runtime_guard_total=3,
        health_prediction_total=2,
        observation_total=1,
        batch_failure_total=4,
        validation_total=2,
        acceptance_total=1,
        markdown_path="digest.md",
        html_path="digest.html",
        pdf_path="digest.pdf",
        json_path="digest.json",
        site_scope_label="全部站点",
        signoff_status="待签收",
        archived=False,
        distribution_records=[],
        summary_items=["运行守护联动 3 次", "健康预测自动联动 2 次"],
    )


def test_ops_periodic_report_center_page_renders_reports(qtbot, monkeypatch, tmp_path):
    weekly = _report("weekly")
    monthly = _report("monthly")
    monkeypatch.setattr(
        page_module,
        "list_ops_periodic_digest_reports",
        lambda **kwargs: [weekly, monthly] if kwargs.get("period_type") in {None, "全部"} else [monthly],
    )
    monkeypatch.setattr(
        page_module,
        "list_ops_periodic_digest_schedules",
        lambda **kwargs: [
            SimpleNamespace(
                schedule_id="schedule_001",
                period_type="weekly",
                site_scope_label="全部站点",
                hour=9,
                minute=0,
                auto_archive=True,
                last_run_at="",
                next_run_at="2026-04-23 09:00:00",
            )
        ],
    )
    monkeypatch.setattr(page_module, "list_multi_site_registry_groups", lambda **kwargs: ["华东"])
    monkeypatch.setattr(page_module, "list_multi_site_registry_sites", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "generate_ops_periodic_digest_report", lambda **kwargs: weekly)
    monkeypatch.setattr(page_module.ToastNotification, "show_message", staticmethod(lambda *args, **kwargs: None))

    page = page_module.OpsPeriodicReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._table.rowCount() == 2
    assert page._table.columnCount() == 11
    assert page._schedule_table.rowCount() == 1
    assert "周报/月报台账 2 份" in page._summary_lbl.text()

    page._period_combo.setCurrentIndex(page._period_combo.findData("monthly"))
    assert page._table.rowCount() == 1


def test_ops_periodic_report_center_registered_in_navigation_and_layout(qtbot):
    nav = NavBar()
    qtbot.addWidget(nav)
    assert "ops_governance_hub" in nav._buttons
    assert "ops_periodic_report_center" not in nav._buttons

    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)
    assert "ops_periodic_report_center" not in manager._lazy_registry
    assert "ops_governance_hub" in manager._lazy_registry
    assert manager._resolve_page_alias("ops_periodic_report_center") == (
        "ops_governance_hub",
        {"ops_governance_tab": "ops_periodic_report_center"},
    )
