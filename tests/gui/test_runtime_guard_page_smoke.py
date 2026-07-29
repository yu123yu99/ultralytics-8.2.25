from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QDialog, QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets import runtime_guard_page as page_module
from yolov8.gui.widgets import runtime_guard_notification_worker as worker_module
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
        "list_runtime_guard_notification_deliveries",
        lambda **kwargs: [
            SimpleNamespace(
                completed_at="2026-04-21 18:30:00",
                status="success",
                sla_ms=1000.0,
                channel_results={"wxwork": True},
                channel_latency_ms={"wxwork": 125.0},
            )
        ],
    )
    monkeypatch.setattr(
        page_module,
        "summarize_runtime_guard_alerts",
        lambda **kwargs: {"total_count": 0},
    )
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
    assert page._history_tabs.count() == 6
    assert page._history_tabs.tabText(0) == "资源趋势"
    assert page._history_tabs.tabText(2) == "告警处置"
    assert page._history_tabs.tabText(3) == "通知 SLA"
    assert page._history_tabs.tabText(5) == "支持矩阵"
    assert page._history_window_combo.currentData() == 24
    assert page._history_export_btn.text() == "导出 CSV"
    assert page._trend_panel.point_count == 1
    assert page._delivery_trend_panel.point_count == 1
    assert page._sample_table.rowCount() == 1
    assert page._sample_table.item(0, 3).text() == "- / -"
    assert page._sample_table.item(0, 4).text() == "18.5"
    assert page._sample_table.item(0, 6).text() == "正常"
    assert "长期运行守护快照" in page._detail_text.toPlainText()
    assert "中文修复建议" in page._detail_text.toPlainText()
    assert "运行守护快照已刷新" in page._status_lbl.text()


def test_runtime_guard_page_shows_gpu_source_and_pressure_state(qtbot, monkeypatch):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        page_module,
        "collect_runtime_guard_snapshot",
        lambda **kwargs: _snapshot(
            gpu_available=True,
            gpu_provider="nvidia_smi",
            gpu_memory_pct=21.8,
            gpu_memory_scope="device",
            gpu_temperature_c=65.0,
            gpu_temperature_provider="nvidia_smi",
            thermal_state="yellow",
            hardware_watchdog_running=True,
            inference_gateway_available=True,
            inference_memory_alert_active=True,
            inference_degraded=True,
            inference_pressure_episode_id="memory-pressure-3",
            inference_cleanup_count=2,
            inference_cleanup_attempt_count=3,
        ),
    )
    monkeypatch.setattr(page_module, "list_stability_samples", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_stability_inspections", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_stability_period_reports", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_runtime_guard_alert_events", lambda **kwargs: [])
    monkeypatch.setattr(
        page_module,
        "summarize_runtime_guard_alerts",
        lambda **kwargs: {"total_count": 0},
    )

    page = page_module.RuntimeGuardPage()
    qtbot.addWidget(page)
    page._refresh()

    assert page._gpu_card.value_label.text() == "21.8%"
    assert "65.0°C" in page._gpu_card.detail_label.text()
    assert "nvidia_smi / 整卡" in page._gpu_card.detail_label.text()
    assert page._gpu_card.property("state") == "warning"
    assert page._pressure_card.value_label.text() == "分辨率降级"
    assert page._pressure_card.property("state") == "critical"
    assert "memory-pressure-3" in page._pressure_card.detail_label.text()
    assert "缓存清理 2/3" in page._pressure_card.detail_label.text()


def test_runtime_guard_history_normalizes_legacy_string_flags(qtbot, monkeypatch):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    page = page_module.RuntimeGuardPage()
    qtbot.addWidget(page)
    monkeypatch.setattr(page, "_refresh_support_panel", lambda: None)
    sample = SimpleNamespace(
        sampled_at="2026-07-10 12:00:00",
        memory_mb=512.0,
        cpu_percent=20.0,
        gpu_memory_pct="bad",
        gpu_temperature_c=float("nan"),
        fps=18.0,
        thread_count=8,
        inference_degraded="false",
        inference_memory_alert_active="0",
        error_count=0,
    )

    page._populate_sample_table([sample])

    assert page._sample_table.item(0, 3).text() == "- / -"
    assert page._sample_table.item(0, 6).text() == "正常"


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


def test_runtime_guard_history_window_and_csv_export(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    query_calls = []
    export_calls = []
    notifications = []
    monkeypatch.setattr(
        page_module,
        "list_stability_samples",
        lambda **kwargs: query_calls.append(kwargs) or [],
    )
    monkeypatch.setattr(
        page_module,
        "export_stability_samples_csv",
        lambda **kwargs: export_calls.append(kwargs)
        or {
            "csv_path": str(tmp_path / "stability.csv"),
            "sample_count": 7,
        },
    )
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.RuntimeGuardPage(project_root=tmp_path)
    qtbot.addWidget(page)
    one_hour_index = page._history_window_combo.findData(1)
    page._history_window_combo.setCurrentIndex(one_hour_index)
    page._history_export_btn.click()

    assert query_calls[-1]["limit"] == 5000
    query_window = query_calls[-1]["end_at"] - query_calls[-1]["start_at"]
    assert timedelta(minutes=59) < query_window < timedelta(minutes=61)
    assert export_calls[-1]["limit"] == 5000
    export_window = export_calls[-1]["end_at"] - export_calls[-1]["start_at"]
    assert timedelta(minutes=59) < export_window < timedelta(minutes=61)
    assert page._last_export_path.endswith("stability.csv")
    assert page._status_lbl.objectName() == "StatusSuccessLabel"
    assert notifications[-1][1] == "OK"


def test_runtime_guard_page_opens_latest_export_directory(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    export_dir = tmp_path / "exports"
    export_dir.mkdir()
    export_path = export_dir / "stability.csv"
    export_path.write_text("header\n", encoding="utf-8")
    opened = []
    monkeypatch.setattr(
        page_module.QDesktopServices,
        "openUrl",
        staticmethod(lambda url: opened.append(url.toLocalFile()) or True),
    )
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda *_args, **_kwargs: None),
    )

    page = page_module.RuntimeGuardPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._last_export_path = str(export_path)
    page._history_open_export_btn.click()

    assert [Path(path) for path in opened] == [export_dir]
    assert page._status_lbl.objectName() == "StatusSuccessLabel"
    assert "已打开 CSV 导出目录" in page._status_lbl.text()


def test_runtime_guard_page_bulk_disposition_retry_and_audit_export(
    qtbot,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    bulk_calls = []
    retry_calls = []
    audit_calls = []
    notifications = []
    monkeypatch.setattr(
        page_module,
        "bulk_update_runtime_guard_alert_events",
        lambda event_ids, **kwargs: bulk_calls.append((event_ids, kwargs))
        or [SimpleNamespace(event_id=event_id, status="处理中") for event_id in event_ids],
    )
    monkeypatch.setattr(
        page_module,
        "retry_runtime_guard_alert_notification",
        lambda event_id, **kwargs: retry_calls.append((event_id, kwargs))
        or SimpleNamespace(event_id=event_id, notification_sent=True),
    )
    monkeypatch.setattr(
        page_module,
        "export_runtime_guard_alert_audit",
        lambda **kwargs: audit_calls.append(kwargs)
        or {
            "csv_path": str(tmp_path / "runtime_guard_audit.csv"),
            "event_count": 2,
        },
    )
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.RuntimeGuardPage(project_root=tmp_path)
    qtbot.addWidget(page)
    monkeypatch.setattr(page, "_refresh", lambda: None)
    page._update_alert_events(["guard_1", "guard_2"], "acknowledge", "批量确认")
    page._retry_alert_notifications(["guard_1", "guard_2"])
    page._export_alert_audit("处理中")

    assert bulk_calls[0][0] == ["guard_1", "guard_2"]
    assert bulk_calls[0][1]["action"] == "acknowledge"
    assert [item[0] for item in retry_calls] == ["guard_1", "guard_2"]
    assert audit_calls[0]["status"] == "处理中"
    assert audit_calls[0]["limit"] == 5000
    assert audit_calls[0]["config"] is page._config
    assert page._last_export_path.endswith("runtime_guard_audit.csv")
    assert notifications[-1][1] == "OK"


def test_runtime_guard_page_runs_auto_retry_and_displays_probe_health(
    qtbot,
    monkeypatch,
):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    maintenance_calls = []
    notifications = []
    monkeypatch.setattr(
        page_module,
        "retry_pending_runtime_guard_notifications",
        lambda **kwargs: maintenance_calls.append(kwargs)
        or {
            "attempted_count": 2,
            "succeeded_count": 1,
            "failed_count": 1,
        },
    )
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.RuntimeGuardPage()
    qtbot.addWidget(page)
    monkeypatch.setattr(page, "_refresh", lambda: None)
    page._run_notification_maintenance()
    page._on_notification_probe_done(
        {
            "status": "degraded",
            "enabled_count": 2,
            "healthy_count": 1,
            "failed_count": 1,
            "channels": {"wxwork": True, "dingtalk": False, "smtp": None},
            "checked_at": "2026-07-10 10:05:00",
            "error": "",
        }
    )

    assert maintenance_calls[0]["config"] is page._config
    assert page._notification_maintenance_timer.interval() == 60000
    assert "部分通道发送失败" in page._status_lbl.text()
    assert page._notification_health_snapshot["failed_count"] == 1
    assert page._alert_panel._notification_health.objectName() == "StatusWarningLabel"
    assert notifications[-1][1] == "WARN"


def test_runtime_guard_page_requeues_dead_letter_before_manual_retry(
    qtbot,
    monkeypatch,
):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    calls = []
    monkeypatch.setattr(
        page_module,
        "list_runtime_guard_alert_events",
        lambda **_kwargs: [
            SimpleNamespace(
                event_id="guard_dead",
                notification_dead_letter=True,
            )
        ],
    )
    monkeypatch.setattr(
        page_module,
        "requeue_runtime_guard_notification_dead_letter",
        lambda event_id, **kwargs: calls.append(("requeue", event_id, kwargs)),
    )
    monkeypatch.setattr(
        page_module,
        "retry_runtime_guard_alert_notification",
        lambda event_id, **kwargs: calls.append(("retry", event_id, kwargs))
        or SimpleNamespace(notification_pending=False, notification_sent=True),
    )
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda *_args, **_kwargs: None),
    )

    page = page_module.RuntimeGuardPage()
    qtbot.addWidget(page)
    monkeypatch.setattr(page, "_refresh", lambda: None)
    page._retry_alert_notifications(["guard_dead"])

    assert [call[0] for call in calls] == ["requeue", "retry"]
    assert "死信重投 1" in page._status_lbl.text()
    assert page._status_lbl.objectName() == "StatusSuccessLabel"


def test_runtime_guard_notification_probe_worker_emits_result(qtbot, monkeypatch):
    expected = {
        "status": "healthy",
        "enabled_count": 1,
        "healthy_count": 1,
        "failed_count": 0,
        "channels": {"wxwork": True, "dingtalk": None, "smtp": None},
        "checked_at": "2026-07-10 10:05:00",
        "error": "",
    }
    monkeypatch.setattr(
        worker_module,
        "probe_runtime_guard_notification_channels",
        lambda **_kwargs: expected,
    )
    worker = worker_module.RuntimeGuardNotificationProbeThread()

    with qtbot.waitSignal(worker.result_ready, timeout=2000) as blocker:
        worker.start()
    worker.wait()

    assert blocker.args == [expected]


def test_runtime_guard_delivery_maintenance_worker_emits_result(qtbot, monkeypatch):
    expected = {
        "status": "healthy",
        "integrity": "ok",
        "schema_version": 1,
        "database_size_bytes": 4096,
        "wal_size_bytes": 0,
        "backup_count": 1,
        "actions": ["checkpoint", "backup"],
        "error": "",
    }
    calls = []
    monkeypatch.setattr(
        worker_module,
        "maintain_runtime_guard_delivery_database",
        lambda **kwargs: calls.append(kwargs) or expected,
    )
    worker = worker_module.RuntimeGuardDeliveryMaintenanceThread(
        config="config",
        project_root="project",
        force_backup=True,
    )

    with qtbot.waitSignal(worker.result_ready, timeout=2000) as blocker:
        worker.start()
    worker.wait()

    assert blocker.args == [expected]
    assert calls == [
        {
            "project_root": "project",
            "config": "config",
            "force_backup": True,
        }
    ]


def test_runtime_guard_page_displays_delivery_maintenance_result(
    qtbot,
    monkeypatch,
):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.RuntimeGuardPage()
    qtbot.addWidget(page)
    page._delivery_maintenance_force_backup = True
    result = {
        "status": "healthy",
        "integrity": "ok",
        "schema_version": 1,
        "supported_schema_version": 1,
        "database_path": "D:/ops/delivery.sqlite3",
        "database_size_bytes": 4096,
        "wal_size_bytes": 0,
        "delivery_count": 10,
        "channel_count": 10,
        "backup_count": 2,
        "actions": ["backup"],
        "error": "",
    }

    page._on_delivery_store_maintenance_done(result)

    assert page._delivery_store_health_snapshot == result
    assert "投递库：健康" in page._alert_panel._delivery_store_health.text()
    assert page._delivery_maintenance_timer.interval() == 300000
    assert page._status_lbl.objectName() == "StatusSuccessLabel"
    assert notifications[-1] == ("投递库在线备份已完成", "OK")


def test_runtime_guard_page_opens_recovery_center_and_applies_restore_result(
    qtbot,
    qapp,
    monkeypatch,
):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    created = []

    class _RecoveryDialog(QDialog):
        restore_completed = Signal(dict)

        def __init__(self, parent=None, *, project_root=None, config=None):
            super().__init__(parent)
            self.project_root = project_root
            self.config = config
            created.append(self)

        def wait_for_workers(self):
            return None

    monkeypatch.setattr(page_module, "RuntimeGuardDeliveryRecoveryDialog", _RecoveryDialog)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    page = page_module.RuntimeGuardPage(project_root=Path("D:/ops"))
    qtbot.addWidget(page)
    refreshes = []
    page._refresh = lambda: refreshes.append(True)

    page._alert_panel._recovery_button.click()
    qapp.processEvents()
    page._open_delivery_recovery_center()

    assert len(created) == 1
    assert page._delivery_recovery_dialog is created[0]
    assert created[0].project_root == Path("D:/ops")

    result = {
        "status": "recovered",
        "integrity": "ok",
        "database_size_bytes": 4096,
        "wal_size_bytes": 0,
        "backup_count": 3,
        "delivery_count": 8,
        "channel_count": 12,
        "error": "",
    }
    created[0].restore_completed.emit(result)
    qapp.processEvents()

    assert page._delivery_store_health_snapshot == result
    assert "投递库：已恢复" in page._alert_panel._delivery_store_health.text()
    assert refreshes == [True]
    assert notifications[-1] == ("投递库恢复完成", "OK")

    created[0].accept()
    qapp.processEvents()
    assert page._delivery_recovery_dialog is None


def test_runtime_guard_page_open_report_without_path_reports_warning(qtbot, monkeypatch):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.RuntimeGuardPage()
    qtbot.addWidget(page)
    page._last_report_path = ""

    page._open_last_report()

    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert "暂无可打开的稳定性报告" in page._status_lbl.text()
    assert notifications[-1][1] == "WARN"


def test_runtime_guard_page_open_missing_report_reports_error(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.RuntimeGuardPage()
    qtbot.addWidget(page)
    page._last_report_path = str(tmp_path / "missing_report.md")

    page._open_last_report()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "报告文件不存在" in page._status_lbl.text()
    assert "missing_report.md" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_runtime_guard_page_open_report_failure_reports_error(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    report_path = tmp_path / "stability_daily.md"
    report_path.write_text("# report\n", encoding="utf-8")
    notifications = []
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    monkeypatch.setattr(
        page_module.QDesktopServices,
        "openUrl",
        staticmethod(lambda _url: False),
    )

    page = page_module.RuntimeGuardPage()
    qtbot.addWidget(page)
    page._last_report_path = str(report_path)

    page._open_last_report()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "打开稳定性报告失败" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_runtime_guard_page_support_matrix_visible(qtbot, monkeypatch):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(page_module, "collect_runtime_guard_snapshot", lambda **kwargs: _snapshot())
    monkeypatch.setattr(page_module, "list_stability_samples", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_stability_inspections", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_runtime_guard_alert_events", lambda **kwargs: [])
    monkeypatch.setattr(page_module, "list_stability_period_reports", lambda **kwargs: [])
    monkeypatch.setattr(
        page_module,
        "summarize_runtime_guard_alerts",
        lambda **kwargs: {"total_count": 0},
    )

    page = page_module.RuntimeGuardPage()
    qtbot.addWidget(page)
    page._refresh()

    assert page._support_table.rowCount() > 0
    assert page._support_summary_lbl.text()
    assert page._support_table.item(0, 0).text()


def test_runtime_guard_page_keeps_compact_minimum_width(qtbot, qapp, monkeypatch):
    monkeypatch.setattr(page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    page = page_module.RuntimeGuardPage()
    qtbot.addWidget(page)
    page._report_card.set_value("daily", "C:\\" + "very_long_report_path_" * 40)
    page._history_tabs.setCurrentWidget(page._alert_scroll)
    page.resize(740, 700)
    page.show()
    qapp.processEvents()

    assert page.minimumSizeHint().width() <= 740
    assert page.minimumSizeHint().height() <= 700
    assert page.width() <= 740
    assert page.height() <= 700
    for label in (
        page._alert_panel._lifecycle_summary,
        page._alert_panel._delivery_summary,
        page._alert_panel._notification_health,
        page._alert_panel._delivery_store_health,
    ):
        assert label.height() >= 18
    assert page._alert_panel._probe_button.height() == 32
    assert page._alert_panel._backup_button.height() == 32
    assert (
        page._alert_panel._lifecycle_summary.geometry().bottom()
        < page._alert_panel._notification_health.geometry().top()
    )
    assert (
        page._alert_panel._notification_health.geometry().bottom()
        < page._alert_panel._delivery_store_health.geometry().top()
    )
    assert page._alert_scroll.verticalScrollBar().maximum() > 0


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
