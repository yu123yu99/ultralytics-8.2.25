from types import SimpleNamespace

from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets import runtime_guard_page as page_module
from yolov8.gui.widgets.nav_bar import NavBar
from yolov8.gui.widgets.runtime_guard_page_helpers import RuntimeGuardSnapshot


def _snapshot(**overrides):
    data = {
        "checked_at": "2026-04-21 18:30:00",
        "uptime_s": 3661,
        "memory_mb": 512.5,
        "cpu_percent": 12.3,
        "gpu_summary": "CUDA 可用，显存剩余 4096 MB / 总计 8192 MB",
        "fps": 18.5,
        "top_level_windows": 1,
        "qt_widget_count": 36,
        "qtimer_count": 4,
        "active_qtimer_count": 2,
        "qthread_count": 3,
        "running_qthread_count": 1,
        "python_thread_count": 8,
        "tray_count": 1,
        "video_thread_running": True,
        "startup_thread_running": False,
        "control_scan_threads": 0,
        "warnings": [],
        "suggestions": ["暂无需要处理的运行守护建议，请保持定期采样和日报归档。"],
    }
    data.update(overrides)
    return RuntimeGuardSnapshot(**data)


def test_runtime_guard_page_refreshes_snapshot_and_samples(qtbot, monkeypatch):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(page_module, "collect_runtime_guard_snapshot", lambda **kwargs: _snapshot())
    monkeypatch.setattr(
        page_module,
        "list_stability_samples",
        lambda **kwargs: [
            SimpleNamespace(
                sampled_at="2026-04-21 18:30:00",
                memory_mb=512.5,
                cpu_percent=12.3,
                fps=18.5,
                thread_count=8,
                error_count=0,
            )
        ],
    )
    monkeypatch.setattr(page_module, "list_stability_inspections", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_runtime_guard_alert_events", lambda **kwargs: [])
    monkeypatch.setattr(
        page_module,
        "list_stability_period_reports",
        lambda **kwargs: [
            SimpleNamespace(
                generated_at="2026-04-21 18:30:00",
                period="daily",
                report_path="runs/ops_center/stability_reports/stability_daily.md",
                sample_count=1,
                avg_memory_mb=512.5,
                avg_fps=18.5,
                max_error_count=0,
            )
        ],
    )

    page = page_module.RuntimeGuardPage()
    qtbot.addWidget(page)
    page._refresh()

    assert page._uptime_card.value_label.text() == "1 小时 1 分钟"
    assert page._memory_card.value_label.text() == "512.5 MB"
    assert page._gpu_card.value_label.text() == "CUDA"
    assert page._sample_table.rowCount() == 1
    assert page._sample_table.item(0, 3).text() == "18.5"
    assert "长期运行守护快照" in page._detail_text.toPlainText()
    assert "中文修复建议" in page._detail_text.toPlainText()
    assert "运行守护快照已刷新" in page._status_lbl.text()


def test_runtime_guard_page_records_inspection_and_reports(qtbot, monkeypatch):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(page_module, "collect_runtime_guard_snapshot", lambda **kwargs: _snapshot(fps=21.5))
    monkeypatch.setattr(page_module, "list_stability_samples", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_stability_inspections", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_stability_period_reports", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_runtime_guard_alert_events", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "link_runtime_guard_alerts", lambda **kwargs: [])

    sample_calls = []
    inspection_calls = []
    report_calls = []
    notifications = []
    monkeypatch.setattr(
        page_module,
        "record_stability_sample",
        lambda **kwargs: sample_calls.append(kwargs) or SimpleNamespace(sampled_at="2026-04-21 18:30:00"),
    )
    monkeypatch.setattr(
        page_module,
        "run_stability_inspection",
        lambda **kwargs: inspection_calls.append(kwargs)
        or SimpleNamespace(report_path="runs/ops_center/stability_reports/inspection.md"),
    )
    monkeypatch.setattr(
        page_module,
        "generate_stability_period_report",
        lambda **kwargs: report_calls.append(kwargs)
        or SimpleNamespace(
            period=kwargs.get("period", "daily"),
            report_path=f"runs/ops_center/stability_reports/{kwargs.get('period', 'daily')}.md",
        ),
    )
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.RuntimeGuardPage()
    qtbot.addWidget(page)
    page.feed_stats({"fps": 21.5})

    page._record_manual_sample()
    page._run_inspection()
    page._generate_period_report("weekly")

    assert sample_calls and sample_calls[-1]["fps"] == 21.5
    assert inspection_calls and inspection_calls[-1]["fps"] == 21.5
    assert report_calls[-1]["period"] == "weekly"
    assert notifications[-3][0].startswith("运行守护采样已记录")
    assert notifications[-2][0].startswith("稳定性巡检已完成")
    assert notifications[-1][0].startswith("稳定性周报已生成")


def test_runtime_guard_page_links_alert_tickets(qtbot, monkeypatch):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(page_module, "collect_runtime_guard_snapshot", lambda **kwargs: _snapshot())
    monkeypatch.setattr(page_module, "list_stability_samples", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_stability_inspections", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_stability_period_reports", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_runtime_guard_alert_events", lambda **kwargs: [])
    monkeypatch.setattr(
        page_module,
        "link_runtime_guard_alerts",
        lambda **kwargs: [
            SimpleNamespace(
                created_at="2026-04-21 18:40:00",
                category="线程过多",
                severity="高",
                ticket_id="ticket_guard",
                summary="运行守护发现线程数达到 120",
            )
        ],
    )
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.RuntimeGuardPage()
    qtbot.addWidget(page)
    page._link_guard_alerts()

    assert "运行守护告警联动已生成 1 条处置工单" in page._status_lbl.text()
    assert notifications[-1][1] == "OK"


def test_runtime_guard_page_support_matrix_visible(qtbot, monkeypatch):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(page_module, "collect_runtime_guard_snapshot", lambda **kwargs: _snapshot())
    monkeypatch.setattr(page_module, "list_stability_samples", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_stability_inspections", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_runtime_guard_alert_events", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_stability_period_reports", lambda **kwargs: [])

    page = page_module.RuntimeGuardPage()
    qtbot.addWidget(page)
    page._refresh()

    assert page._support_table.rowCount() > 0
    assert page._support_summary_lbl.text()
    assert page._support_table.item(0, 0).text()


def test_runtime_guard_page_registered_in_navigation_and_layout(qtbot):
    nav = NavBar()
    qtbot.addWidget(nav)

    assert "runtime_guard" in nav._buttons
    assert nav._buttons["runtime_guard"].toolTip() == "运行守护"
    assert "ops_governance_hub" in nav._buttons
    assert "ops_closed_loop" not in nav._buttons

    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)

    assert "runtime_guard" in manager._lazy_registry
    assert "ops_closed_loop" not in manager._lazy_registry
    assert "ops_governance_hub" in manager._lazy_registry
    assert manager._resolve_page_alias("ops_closed_loop") == (
        "ops_governance_hub",
        {"ops_governance_tab": "ops_closed_loop"},
    )
