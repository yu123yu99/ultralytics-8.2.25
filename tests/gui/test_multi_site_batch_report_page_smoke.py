from types import SimpleNamespace

from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets import multi_site_batch_report_page as page_module
from yolov8.gui.widgets.nav_bar import NavBar


def _summary(tmp_path, **kwargs):
    return SimpleNamespace(
        report_id=kwargs.get("report_id", "summary_001"),
        generated_at=kwargs.get("generated_at", "2026-04-22 10:00:00"),
        task_count=kwargs.get("task_count", 1),
        total_sites=kwargs.get("total_sites", 1),
        success_rate=kwargs.get("success_rate", 100.0),
        total_failures=kwargs.get("total_failures", 0),
        avg_duration_seconds=kwargs.get("avg_duration_seconds", 8.5),
        latest_task_id=kwargs.get("latest_task_id", "task_001"),
        markdown_path=str(kwargs.get("markdown_path", tmp_path / "batch_summary.md")),
        json_path=str(kwargs.get("json_path", tmp_path / "batch_summary.json")),
        failure_reasons=kwargs.get("failure_reasons", []),
        group_distribution=kwargs.get("group_distribution", {"group-a": 1}),
        task_type_distribution=kwargs.get("task_type_distribution", {"validate": 1}),
        rows=kwargs.get("rows", []),
    )


def test_multi_site_batch_report_page_refreshes_summary_and_exports_bundle(qtbot, monkeypatch, tmp_path):
    notifications = []
    monkeypatch.setattr(page_module, "list_multi_site_registry_groups", lambda **kwargs: ["华东", "华南"])
    monkeypatch.setattr(
        page_module,
        "build_multi_site_batch_calendar",
        lambda **kwargs: [
            SimpleNamespace(
                date_label="2026-04-23",
                time_label="02:00",
                entry_type="未来排程",
                title="validate / 华东",
                status="启用",
                site_group="华东",
                priority=2,
                report_path="",
            )
        ],
    )
    monkeypatch.setattr(
        page_module,
        "build_multi_site_batch_report_summary",
        lambda **kwargs: SimpleNamespace(
            report_id="summary_001",
            generated_at="2026-04-22 10:00:00",
            task_count=2,
            total_sites=5,
            success_rate=80.0,
            total_failures=1,
            avg_duration_seconds=13.25,
            latest_task_id="task_002",
            markdown_path=str(tmp_path / "batch_summary.md"),
            json_path=str(tmp_path / "batch_summary.json"),
            failure_reasons=[{"reason": "站点缺少数据集路径", "count": 1}],
            group_distribution={"华东": 3, "华南": 2},
            task_type_distribution={"validate": 2},
            rows=[
                {
                    "task_id": "task_002",
                    "created_at": "2026-04-22 09:00:00",
                    "task_type": "validate",
                    "site_group": "华东",
                    "total_sites": 3,
                    "success_rate": 66.67,
                    "failed_count": 1,
                    "duration_seconds": 15.2,
                    "top_failure_reason": "站点缺少数据集路径",
                    "report_path": str(tmp_path / "task_002.md"),
                },
                {
                    "task_id": "task_001",
                    "created_at": "2026-04-22 08:00:00",
                    "task_type": "validate",
                    "site_group": "华南",
                    "total_sites": 2,
                    "success_rate": 100.0,
                    "failed_count": 0,
                    "duration_seconds": 11.3,
                    "top_failure_reason": "",
                    "report_path": str(tmp_path / "task_001.md"),
                },
            ],
        ),
    )
    monkeypatch.setattr(
        page_module,
        "export_multi_site_batch_report_bundle",
        lambda **kwargs: SimpleNamespace(
            bundle_dir=str(tmp_path / "bundle"),
            manifest_path=str(tmp_path / "bundle" / "manifest.md"),
            html_path=str(tmp_path / "bundle" / "manifest.html"),
            pdf_path=str(tmp_path / "bundle" / "manifest.pdf"),
        ),
    )
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.MultiSiteBatchReportPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._task_card.value_label.text() == "2"
    assert page._success_card.value_label.text() == "80.00%"
    assert page._failure_table.rowCount() == 1
    assert page._group_table.rowCount() == 2
    assert page._summary_table.rowCount() == 2
    assert page._calendar_month_table.rowCount() >= 1
    assert page._calendar_table.rowCount() == 1
    assert page._calendar_table.item(0, 2).text() == "未来排程"
    assert "站点缺少数据集路径" in page._detail_text.toPlainText()

    page._export_bundle()
    assert page._status_lbl.text().startswith("批量任务报告已导出")
    assert any("HTML/PDF 导出已完成" in message for message, _level in notifications)


def test_multi_site_batch_report_page_registered_in_navigation_and_layout(qtbot):
    nav = NavBar()
    qtbot.addWidget(nav)
    assert "multi_site_ops_center" in nav._buttons
    assert "multi_site_batch_report" not in nav._buttons

    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)
    assert "multi_site_batch_report" not in manager._lazy_registry
    assert "multi_site_ops_center" in manager._lazy_registry
    assert manager._resolve_page_alias("multi_site_batch_report") == (
        "multi_site_ops_center",
        {"multi_site_tab": "multi_site_batch_report"},
    )


def test_multi_site_batch_report_page_support_matrix_visible(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(page_module, "list_multi_site_registry_groups", lambda **kwargs: ["group-a"])
    monkeypatch.setattr(page_module, "build_multi_site_batch_calendar", lambda **kwargs: [])
    monkeypatch.setattr(
        page_module,
        "build_multi_site_batch_report_summary",
        lambda **kwargs: SimpleNamespace(
            report_id="summary_001",
            generated_at="2026-04-22 10:00:00",
            task_count=1,
            total_sites=1,
            success_rate=100.0,
            total_failures=0,
            avg_duration_seconds=8.5,
            latest_task_id="task_001",
            markdown_path=str(tmp_path / "batch_summary.md"),
            json_path=str(tmp_path / "batch_summary.json"),
            failure_reasons=[],
            group_distribution={"group-a": 1},
            task_type_distribution={"validate": 1},
            rows=[],
        ),
    )

    page = page_module.MultiSiteBatchReportPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._support_table.rowCount() > 0
    assert page._support_summary_lbl.text()
    assert page._support_table.item(0, 0).text()


def test_multi_site_batch_report_page_refresh_filter_failure_reports_error(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(
        page_module,
        "list_multi_site_registry_groups",
        lambda **kwargs: (_ for _ in ()).throw(OSError("group registry locked")),
    )
    monkeypatch.setattr(page_module, "build_multi_site_batch_calendar", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "build_multi_site_batch_report_summary", lambda **kwargs: _summary(tmp_path))

    page = page_module.MultiSiteBatchReportPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert "group registry locked" in page._status_lbl.text()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert page._group_combo.signalsBlocked() is False
    assert page._summary_table.rowCount() == 0
    assert page._calendar_table.rowCount() == 0
    assert "group registry locked" in page._detail_text.toPlainText()


def test_multi_site_batch_report_page_export_failure_reports_error(qtbot, monkeypatch, tmp_path):
    notifications = []
    monkeypatch.setattr(page_module, "list_multi_site_registry_groups", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "build_multi_site_batch_calendar", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "build_multi_site_batch_report_summary", lambda **kwargs: _summary(tmp_path))
    monkeypatch.setattr(
        page_module,
        "export_multi_site_batch_report_bundle",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("bundle export locked")),
    )
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.MultiSiteBatchReportPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._export_bundle()

    assert "bundle export locked" in page._status_lbl.text()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert notifications[-1][1] == "ERROR"
    assert "bundle export locked" in notifications[-1][0]


def test_multi_site_batch_report_page_open_failure_reports_error(qtbot, monkeypatch, tmp_path):
    notifications = []
    report_path = tmp_path / "batch_summary.md"
    report_path.write_text("# batch summary", encoding="utf-8")
    monkeypatch.setattr(page_module, "list_multi_site_registry_groups", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "build_multi_site_batch_calendar", lambda **kwargs: [])
    monkeypatch.setattr(
        page_module,
        "build_multi_site_batch_report_summary",
        lambda **kwargs: _summary(tmp_path, markdown_path=report_path),
    )
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    monkeypatch.setattr(page_module.QDesktopServices, "openUrl", staticmethod(lambda url: False))

    page = page_module.MultiSiteBatchReportPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._open_last_report()

    assert "打开批量汇总报告失败" in page._status_lbl.text()
    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert notifications[-1][1] == "ERROR"
    assert "打开批量汇总报告失败" in notifications[-1][0]
