from types import SimpleNamespace

from PySide6.QtCore import QItemSelectionModel

from yolov8.gui.widgets.runtime_guard_alert_panel import RuntimeGuardAlertPanel
from yolov8.utils.runtime_guard_alert_policy import RuntimeGuardAlertPolicy


def _policy():
    return RuntimeGuardAlertPolicy(
        sample_window=12,
        memory_growth_mb=512.0,
        max_threads=80,
        min_fps=5.0,
        consecutive_samples=3,
        gpu_memory_pct=85.0,
        gpu_temperature_c=75.0,
        pressure_samples=3,
        cooldown_minutes=30.0,
    )


def test_runtime_guard_alert_panel_edits_policy_and_emits_disposition(qtbot):
    panel = RuntimeGuardAlertPanel()
    qtbot.addWidget(panel)
    panel.set_policy(_policy())
    events = [
        SimpleNamespace(
            event_id="guard_001",
            created_at="2026-07-10 10:00:00",
            category="GPU 显存持续偏高",
            severity="高",
            status="待确认",
            metric_value=91.5,
            ticket_id="ticket_001",
        )
    ]
    panel.set_events(events)
    saved = []
    acknowledged = []
    panel.save_requested.connect(saved.append)
    panel.acknowledge_requested.connect(lambda event_ids, note: acknowledged.append((event_ids, note)))

    panel._controls["gpu_memory_pct"].setValue(82.0)
    panel._save_button.click()
    panel._event_table.selectRow(0)
    panel._note_edit.setText("已降低并发")
    panel._ack_button.click()

    assert saved[-1]["gpu_memory_pct"] == 82.0
    assert panel.selected_event_id() == "guard_001"
    assert acknowledged == [(["guard_001"], "已降低并发")]
    assert panel._recover_button.isEnabled()


def test_runtime_guard_alert_panel_disables_actions_for_recovered_event(qtbot):
    panel = RuntimeGuardAlertPanel()
    qtbot.addWidget(panel)
    panel.set_events(
        [
            SimpleNamespace(
                event_id="guard_recovered",
                created_at="2026-07-10 10:00:00",
                category="GPU 温度持续偏高",
                severity="高",
                status="已恢复",
                metric_value=80.0,
                ticket_id="ticket_recovered",
            )
        ]
    )
    panel._event_table.selectRow(0)

    assert panel._ack_button.isEnabled() is False
    assert panel._recover_button.isEnabled() is False


def test_runtime_guard_alert_panel_filters_and_emits_batch_actions(qtbot):
    panel = RuntimeGuardAlertPanel()
    qtbot.addWidget(panel)
    events = [
        SimpleNamespace(
            event_id="guard_pending",
            created_at="2026-07-10 10:00:00",
            category="GPU 显存持续偏高",
            severity="高",
            status="待确认",
            notification_sent=False,
            notification_attempt_count=1,
            metric_value=91.0,
            ticket_id="ticket_1",
        ),
        SimpleNamespace(
            event_id="guard_processing",
            created_at="2026-07-10 10:01:00",
            category="GPU 温度持续偏高",
            severity="高",
            status="处理中",
            notification_sent=False,
            notification_attempt_count=2,
            metric_value=80.0,
            ticket_id="ticket_2",
        ),
        SimpleNamespace(
            event_id="guard_recovered",
            created_at="2026-07-10 10:02:00",
            category="推理内存压力持续",
            severity="中",
            status="已恢复",
            notification_sent=True,
            notification_attempt_count=1,
            metric_value=3.0,
            ticket_id="ticket_3",
        ),
    ]
    panel.set_events(events)
    recovered_index = panel._status_filter.findData("已恢复")
    panel._status_filter.setCurrentIndex(recovered_index)
    assert panel._event_table.rowCount() == 1
    assert panel._event_table.item(0, 3).text() == "已恢复"

    panel._status_filter.setCurrentIndex(panel._status_filter.findData(""))
    selection = panel._event_table.selectionModel()
    flags = QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows
    selection.select(panel._event_table.model().index(0, 0), flags)
    selection.select(panel._event_table.model().index(1, 0), flags)
    retried = []
    audited = []
    probes = []
    panel.retry_notification_requested.connect(retried.append)
    panel.audit_export_requested.connect(audited.append)
    panel.health_probe_requested.connect(lambda: probes.append(True))
    panel._retry_button.click()
    panel._audit_button.click()
    panel._probe_button.click()
    panel.set_alert_summary(
        {
            "total_count": 3,
            "pending_count": 1,
            "processing_count": 1,
            "recovered_count": 1,
            "notification_delivery_rate_pct": 66.7,
            "notification_failed_count": 1,
            "notification_exhausted_count": 0,
            "acknowledgement_rate_pct": 66.7,
            "recovery_rate_pct": 33.3,
            "average_acknowledge_minutes": 2.0,
            "average_recovery_minutes": 5.0,
        }
    )
    panel.set_notification_health(
        {
            "status": "degraded",
            "enabled_count": 2,
            "healthy_count": 1,
            "channels": {"wxwork": True, "dingtalk": False, "smtp": None},
            "checked_at": "2026-07-10 10:05:00",
        }
    )

    assert panel.selected_event_ids() == ["guard_pending", "guard_processing"]
    assert retried == [["guard_pending", "guard_processing"]]
    assert audited == [""]
    assert probes == [True]
    assert "告警 3" in panel._lifecycle_summary.text()
    assert "66.7%" in panel._delivery_summary.text()
    assert panel._notification_health.objectName() == "StatusWarningLabel"
    assert "企业微信：正常" in panel._notification_health.toolTip()


def test_runtime_guard_alert_panel_shows_channel_delivery_state(qtbot):
    panel = RuntimeGuardAlertPanel()
    qtbot.addWidget(panel)
    event = SimpleNamespace(
        event_id="guard_partial",
        created_at="2026-07-10 10:00:00",
        category="GPU 显存持续偏高",
        severity="高",
        status="处理中",
        notification_sent=False,
        notification_pending=False,
        notification_attempt_count=1,
        notification_channel_results={"wxwork": True, "dingtalk": False},
        notification_channel_attempts={"wxwork": 1, "dingtalk": 2},
        notification_error="通道发送失败：dingtalk",
        metric_value=91.0,
        ticket_id="ticket_partial",
    )
    panel.set_events([event])
    panel._event_table.selectRow(0)

    assert panel._event_table.item(0, 4).text() == "部分失败"
    assert "企业微信：成功 / 尝试 1 次" in panel._event_table.item(0, 4).toolTip()
    assert "钉钉：失败 / 尝试 2 次" in panel._event_table.item(0, 4).toolTip()
    assert panel._retry_button.isEnabled() is True

    event.notification_dead_letter = True
    event.notification_dead_letter_at = "2026-07-10 10:05:00"
    event.notification_dead_letter_cycle = 2
    event.notification_escalation_ticket_id = "ticket_escalation"
    event.notification_escalation_level = 2
    event.notification_escalation_assignee = "运维负责人"
    panel.set_events([event])
    panel._event_table.selectRow(0)

    assert panel._event_table.item(0, 4).text() == "死信"
    assert panel._retry_button.text() == "重投死信"
    assert "升级工单：ticket_escalation" in panel._event_table.item(0, 4).toolTip()
    assert "死信周期：2" in panel._event_table.item(0, 4).toolTip()
    assert "升级路由：L2 / 运维负责人" in panel._event_table.item(0, 4).toolTip()

    event.notification_dead_letter = False
    event.notification_pending = True
    panel.set_events([event])
    panel._event_table.selectRow(0)

    assert panel._event_table.item(0, 4).text() == "发送中"
    assert panel._retry_button.isEnabled() is False


def test_runtime_guard_alert_panel_shows_delivery_store_health_and_backup(qtbot):
    panel = RuntimeGuardAlertPanel()
    qtbot.addWidget(panel)
    backup_requests = []
    recovery_requests = []
    panel.delivery_backup_requested.connect(lambda: backup_requests.append(True))
    panel.delivery_recovery_requested.connect(lambda: recovery_requests.append(True))

    panel.set_delivery_store_health(
        {
            "status": "healthy",
            "integrity": "ok",
            "schema_version": 1,
            "supported_schema_version": 1,
            "database_path": "D:/ops/delivery.sqlite3",
            "database_size_bytes": 2 * 1024 * 1024,
            "wal_size_bytes": 64 * 1024,
            "delivery_count": 120,
            "channel_count": 180,
            "backup_count": 3,
            "last_backup_at": "2026-07-10 10:00:00",
            "last_checkpoint_at": "2026-07-10 10:05:00",
            "last_vacuum_at": "",
            "last_recovery_action": "restored",
            "last_recovery_at": "2026-07-10 09:55:00",
            "error": "",
        }
    )
    panel._backup_button.click()
    panel._recovery_button.click()

    assert "投递库：健康" in panel._delivery_store_health.text()
    assert "2.0 MB" in panel._delivery_store_health.text()
    assert "备份 3" in panel._delivery_store_health.text()
    assert "完整性 ok" in panel._delivery_store_health.toolTip()
    assert "最后恢复：restored 2026-07-10 09:55:00" in panel._delivery_store_health.toolTip()
    assert panel._delivery_store_health.objectName() == "StatusSuccessLabel"
    assert backup_requests == [True]
    assert recovery_requests == [True]
    assert panel._recovery_button.toolTip() == "管理投递库备份与恢复"

    panel.set_delivery_store_health(running=True)
    assert panel._backup_button.isEnabled() is False
    assert panel._delivery_store_health.text() == "投递库：维护中"
