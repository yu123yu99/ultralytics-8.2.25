from types import SimpleNamespace

from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets import ops_periodic_report_center_page as page_module
from yolov8.gui.widgets.nav_bar import NavBar


def _report(period_type="weekly", **kwargs):
    return SimpleNamespace(
        report_id=kwargs.get("report_id", "digest_001"),
        generated_at=kwargs.get("generated_at", "2026-04-22 10:00:00"),
        period_type=period_type,
        period_label=kwargs.get("period_label", "2026-04-16 至 2026-04-22"),
        runtime_guard_total=kwargs.get("runtime_guard_total", 3),
        health_prediction_total=kwargs.get("health_prediction_total", 2),
        observation_total=kwargs.get("observation_total", 1),
        batch_failure_total=kwargs.get("batch_failure_total", 4),
        validation_total=kwargs.get("validation_total", 2),
        acceptance_total=kwargs.get("acceptance_total", 1),
        markdown_path=kwargs.get("markdown_path", "digest.md"),
        html_path=kwargs.get("html_path", "digest.html"),
        pdf_path=kwargs.get("pdf_path", "digest.pdf"),
        json_path=kwargs.get("json_path", "digest.json"),
        site_scope_label=kwargs.get("site_scope_label", "全部站点"),
        signoff_status=kwargs.get("signoff_status", "待签收"),
        archived=kwargs.get("archived", False),
        distribution_records=kwargs.get("distribution_records", []),
        summary_items=kwargs.get("summary_items", ["运行守护联动 3 次", "健康预测自动联动 2 次"]),
    )


def _install_report_center_dependencies(
    monkeypatch,
    *,
    reports=None,
    schedules=None,
    groups=None,
    sites=None,
    generated_report=None,
    export_payload=None,
):
    reports = list(reports) if reports is not None else [_report()]
    schedules = (
        list(schedules)
        if schedules is not None
        else [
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
        ]
    )
    groups = list(groups) if groups is not None else ["华东"]
    sites = list(sites) if sites is not None else []
    generated_report = generated_report or (reports[0] if reports else _report())
    export_payload = export_payload or {"report_total": len(reports), "zip_path": "digest_bundle.zip"}

    monkeypatch.setattr(page_module, "list_ops_periodic_digest_reports", lambda **_kwargs: list(reports))
    monkeypatch.setattr(page_module, "list_ops_periodic_digest_schedules", lambda **_kwargs: list(schedules))
    monkeypatch.setattr(page_module, "list_multi_site_registry_groups", lambda **_kwargs: list(groups))
    monkeypatch.setattr(page_module, "list_multi_site_registry_sites", lambda **_kwargs: list(sites))
    monkeypatch.setattr(page_module, "generate_ops_periodic_digest_report", lambda **_kwargs: generated_report)
    monkeypatch.setattr(page_module, "export_ops_periodic_digest_bundle", lambda *args, **_kwargs: dict(export_payload))
    monkeypatch.setattr(page_module, "save_ops_periodic_digest_schedule", lambda **_kwargs: schedules[0])
    monkeypatch.setattr(page_module, "run_due_ops_periodic_digest_schedules", lambda **_kwargs: list(reports))
    monkeypatch.setattr(page_module, "update_ops_periodic_digest_report", lambda *args, **_kwargs: None)
    monkeypatch.setattr(page_module, "record_ops_periodic_digest_distribution", lambda *args, **_kwargs: None)
    monkeypatch.setattr(page_module, "archive_ops_periodic_digest_report", lambda *args, **_kwargs: None)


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


def test_ops_periodic_report_center_refresh_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _install_report_center_dependencies(monkeypatch)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.OpsPeriodicReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)
    assert page._table.rowCount() == 1

    def _raise_refresh_error(**_kwargs):
        raise RuntimeError("digest index locked")

    monkeypatch.setattr(page_module, "list_ops_periodic_digest_reports", _raise_refresh_error)

    page._refresh_reports()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "刷新周报/月报台账失败" in page._status_lbl.text()
    assert "digest index locked" in page._status_lbl.text()
    assert page._table.rowCount() == 0
    assert page._schedule_table.rowCount() == 0
    assert notifications[-1][1] == "ERROR"


def test_ops_periodic_report_center_generate_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _install_report_center_dependencies(monkeypatch)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.OpsPeriodicReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)

    def _raise_generate_error(**_kwargs):
        raise RuntimeError("digest worker failed")

    monkeypatch.setattr(page_module, "generate_ops_periodic_digest_report", _raise_generate_error)

    page._generate_weekly()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "生成周报失败" in page._status_lbl.text()
    assert "digest worker failed" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_ops_periodic_report_center_export_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _install_report_center_dependencies(monkeypatch)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.OpsPeriodicReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._table.selectRow(0)

    def _raise_export_error(*_args, **_kwargs):
        raise RuntimeError("zip writer locked")

    monkeypatch.setattr(page_module, "export_ops_periodic_digest_bundle", _raise_export_error)

    page._export_selected_reports()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "导出周报/月报失败" in page._status_lbl.text()
    assert "zip writer locked" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_ops_periodic_report_center_open_without_report_reports_status(qtbot, monkeypatch, tmp_path):
    _install_report_center_dependencies(monkeypatch, reports=[], schedules=[])
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.OpsPeriodicReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._open_selected_report()

    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert "请先选择一份报告" in page._status_lbl.text()
    assert notifications[-1][1] == "WARN"


def test_ops_periodic_report_center_open_missing_report_reports_error(qtbot, monkeypatch, tmp_path):
    report = _report(pdf_path=str(tmp_path / "missing.pdf"), html_path="", markdown_path="")
    _install_report_center_dependencies(monkeypatch, reports=[report])
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.OpsPeriodicReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._table.selectRow(0)

    page._open_selected_report()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "报告文件不存在" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_ops_periodic_report_center_save_schedule_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _install_report_center_dependencies(monkeypatch)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.OpsPeriodicReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)

    def _raise_save_error(**_kwargs):
        raise RuntimeError("schedule store locked")

    monkeypatch.setattr(page_module, "save_ops_periodic_digest_schedule", _raise_save_error)

    page._save_schedule()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "保存周报/月报排程失败" in page._status_lbl.text()
    assert "schedule store locked" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_ops_periodic_report_center_run_due_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _install_report_center_dependencies(monkeypatch)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.OpsPeriodicReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)

    def _raise_run_error(**_kwargs):
        raise RuntimeError("scheduler unavailable")

    monkeypatch.setattr(page_module, "run_due_ops_periodic_digest_schedules", _raise_run_error)

    page._run_due_schedules()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "运行到期周报/月报排程失败" in page._status_lbl.text()
    assert "scheduler unavailable" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_ops_periodic_report_center_sign_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _install_report_center_dependencies(monkeypatch)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.OpsPeriodicReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._table.selectRow(0)

    def _raise_sign_error(*_args, **_kwargs):
        raise RuntimeError("signoff write denied")

    monkeypatch.setattr(page_module, "update_ops_periodic_digest_report", _raise_sign_error)

    page._sign_selected_reports()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "签收周报/月报失败" in page._status_lbl.text()
    assert "signoff write denied" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_ops_periodic_report_center_distribution_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _install_report_center_dependencies(monkeypatch)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.OpsPeriodicReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._table.selectRow(0)

    def _raise_distribution_error(*_args, **_kwargs):
        raise RuntimeError("distribution log locked")

    monkeypatch.setattr(page_module, "record_ops_periodic_digest_distribution", _raise_distribution_error)

    page._record_distribution()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "记录周报/月报分发失败" in page._status_lbl.text()
    assert "distribution log locked" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_ops_periodic_report_center_archive_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _install_report_center_dependencies(monkeypatch)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.OpsPeriodicReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._table.selectRow(0)

    def _raise_archive_error(*_args, **_kwargs):
        raise RuntimeError("archive volume readonly")

    monkeypatch.setattr(page_module, "archive_ops_periodic_digest_report", _raise_archive_error)

    page._archive_selected_reports()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "归档周报/月报失败" in page._status_lbl.text()
    assert "archive volume readonly" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_ops_periodic_report_center_sign_without_selection_reports_warning(qtbot, monkeypatch, tmp_path):
    _install_report_center_dependencies(monkeypatch, reports=[], schedules=[])
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.OpsPeriodicReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._sign_selected_reports()

    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert "请先选择要签收的报告" in page._status_lbl.text()
    assert notifications[-1][1] == "WARN"


def test_ops_periodic_report_center_distribution_without_selection_reports_warning(qtbot, monkeypatch, tmp_path):
    _install_report_center_dependencies(monkeypatch, reports=[], schedules=[])
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.OpsPeriodicReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._record_distribution()

    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert "请先选择要记录分发的报告" in page._status_lbl.text()
    assert notifications[-1][1] == "WARN"


def test_ops_periodic_report_center_archive_without_selection_reports_warning(qtbot, monkeypatch, tmp_path):
    _install_report_center_dependencies(monkeypatch, reports=[], schedules=[])
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.OpsPeriodicReportCenterPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._archive_selected_reports()

    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert "请先选择要归档的报告" in page._status_lbl.text()
    assert notifications[-1][1] == "WARN"
