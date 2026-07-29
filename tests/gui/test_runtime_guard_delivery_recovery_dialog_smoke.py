from pathlib import Path

from yolov8.gui.utils.qss_loader import load_stylesheet
from yolov8.gui.widgets import runtime_guard_delivery_recovery_worker as worker_module
from yolov8.gui.widgets.runtime_guard_delivery_recovery_dialog import (
    RuntimeGuardDeliveryRecoveryDialog,
)


def _backup(path: Path, **overrides):
    payload = {
        "backup_path": str(path),
        "filename": path.name,
        "created_at": "2026-07-11 09:30:00",
        "backup_kind": "scheduled",
        "size_bytes": 2 * 1024 * 1024,
        "integrity": "ok",
        "checksum_status": "verified",
        "checksum_sha256": "a" * 64,
        "validation_status": "valid",
        "restorable": True,
        "error": "",
        "schema_version": 1,
        "supported_schema_version": 1,
        "delivery_count": 8,
        "channel_count": 12,
        "first_completed_at": "2026-07-10 08:00:00",
        "last_completed_at": "2026-07-11 09:20:00",
        "journal_mode": "delete",
    }
    payload.update(overrides)
    return payload


def _preview(backup):
    return {
        "status": "ready",
        "restorable": True,
        "requires_confirmation": True,
        "preview_token": "preview-token-001",
        "backup": dict(backup),
        "current": {"delivery_count": 10, "integrity": "ok"},
        "impact": {
            "retained_count": 7,
            "removed_count": 3,
            "restored_count": 1,
            "current_count": 10,
            "backup_count": 8,
        },
        "warnings": ["恢复后将移除当前库独有的 3 条投递记录"],
        "error": "",
    }


def test_recovery_dialog_lists_previews_confirms_and_restores(
    qtbot,
    qapp,
    monkeypatch,
    tmp_path,
):
    backup_path = tmp_path / "runtime_guard_delivery_20260711_093000_000000.sqlite3"
    backup = _backup(backup_path)
    restore_calls = []
    monkeypatch.setattr(
        worker_module,
        "list_runtime_guard_delivery_backups",
        lambda **_kwargs: [backup],
    )
    monkeypatch.setattr(
        worker_module,
        "list_runtime_guard_delivery_recovery_audits",
        lambda **_kwargs: [
            {
                "completed_at": "2026-07-11 09:35:00",
                "operator": "测试操作员",
                "status": "success",
                "before_count": 10,
                "after_count": 8,
                "backup_filename": backup_path.name,
                "duration_ms": 25.5,
                "error": "",
            }
        ],
    )
    monkeypatch.setattr(
        worker_module,
        "preview_runtime_guard_delivery_backup",
        lambda *_args, **_kwargs: _preview(backup),
    )

    def _restore(*_args, **kwargs):
        restore_calls.append(kwargs)
        return {
            "status": "recovered",
            "integrity": "ok",
            "actions": ["manual_restore"],
            "database_path": str(tmp_path / "delivery.sqlite3"),
            "delivery_count": 8,
            "channel_count": 12,
            "backup_count": 2,
            "safety_backup_path": str(tmp_path / "safety.sqlite3"),
            "error": "",
        }

    monkeypatch.setattr(
        worker_module,
        "restore_runtime_guard_delivery_backup",
        _restore,
    )
    dialog = RuntimeGuardDeliveryRecoveryDialog(project_root=tmp_path)
    qtbot.addWidget(dialog)
    restored = []
    dialog.restore_completed.connect(restored.append)
    monkeypatch.setattr(dialog, "_confirm_restore", lambda _preview: True)
    post_restore_refresh_statuses = []
    original_refresh = dialog._refresh_backups

    def _record_post_restore_refresh():
        original_refresh()
        post_restore_refresh_statuses.append(dialog._status_label.text())

    monkeypatch.setattr(dialog, "_refresh_backups", _record_post_restore_refresh)
    dialog.resize(720, 560)
    dialog.show()
    qapp.processEvents()

    qtbot.waitUntil(lambda: dialog._backup_table.rowCount() == 1, timeout=5000)
    assert dialog.width() <= 720
    assert dialog._backup_table.item(0, 2).text() == "8"
    assert dialog._backup_table.item(0, 6).text() == "已验证"
    assert dialog._audit_table.rowCount() == 1
    assert dialog._audit_table.item(0, 1).text() == "测试操作员"
    assert dialog._audit_table.item(0, 3).text() == "10 → 8"
    dialog._content_tabs.setCurrentIndex(1)
    qapp.processEvents()
    assert dialog._impact_panel.isVisible() is False
    assert dialog._preview_button.isVisible() is False
    assert dialog._restore_button.isVisible() is False
    dialog._content_tabs.setCurrentIndex(0)
    qapp.processEvents()
    assert dialog._restore_button.isEnabled() is False

    dialog._backup_table.selectRow(0)
    dialog._preview_button.click()
    qtbot.waitUntil(lambda: dialog._restore_button.isEnabled(), timeout=5000)

    assert dialog._impact_values["current_count"].text() == "10"
    assert dialog._impact_values["backup_count"].text() == "8"
    assert dialog._impact_values["removed_count"].text() == "3"
    assert dialog._warning_label.isVisible()

    dialog._restore_button.click()
    qtbot.waitUntil(lambda: len(restored) == 1, timeout=5000)

    assert restored[0]["integrity"] == "ok"
    assert restore_calls[0]["preview_token"] == "preview-token-001"
    qtbot.waitUntil(lambda: len(post_restore_refresh_statuses) == 1, timeout=5000)
    assert "恢复完成" in post_restore_refresh_statuses[0]
    assert "恢复完成" in dialog._status_label.text()
    dialog.wait_for_workers()


def test_recovery_dialog_blocks_invalid_backup(qtbot, qapp, monkeypatch, tmp_path):
    backup_path = tmp_path / "runtime_guard_delivery_20260711_093000_000000.sqlite3"
    backup = _backup(
        backup_path,
        integrity="error: malformed",
        checksum_status="mismatch",
        validation_status="invalid",
        restorable=False,
        error="备份完整性失败",
    )
    monkeypatch.setattr(
        worker_module,
        "list_runtime_guard_delivery_backups",
        lambda **_kwargs: [backup],
    )
    monkeypatch.setattr(
        worker_module,
        "preview_runtime_guard_delivery_backup",
        lambda *_args, **_kwargs: {
            "status": "blocked",
            "restorable": False,
            "backup": dict(backup),
            "current": {},
            "impact": {},
            "warnings": [],
            "error": "备份完整性失败",
        },
    )
    dialog = RuntimeGuardDeliveryRecoveryDialog(project_root=tmp_path)
    qtbot.addWidget(dialog)
    dialog.show()
    qapp.processEvents()

    qtbot.waitUntil(lambda: dialog._backup_table.rowCount() == 1, timeout=5000)
    dialog._backup_table.selectRow(0)
    dialog._preview_button.click()
    qtbot.waitUntil(lambda: dialog._preview_thread is None, timeout=5000)

    assert dialog._restore_button.isEnabled() is False
    assert dialog._status_label.objectName() == "StatusErrorLabel"
    assert "完整性失败" in dialog._status_label.text()

    dialog._preview = {"restorable": True, "backup": dict(backup)}
    dialog._restore_button.setEnabled(True)
    dialog._on_restore_ready(
        {
            "status": "stale",
            "integrity": "error",
            "error": "投递库已在预览后变化，请重新预览",
        }
    )
    assert dialog._preview == {}
    assert dialog._restore_button.isEnabled() is False
    assert dialog._status_label.objectName() == "StatusWarningLabel"
    assert "预览已过期" in dialog._status_label.text()
    dialog.wait_for_workers()


def test_recovery_dialog_follows_dark_and_light_themes(
    qtbot,
    qapp,
    monkeypatch,
    tmp_path,
):
    previous = qapp.styleSheet()
    monkeypatch.setattr(
        worker_module,
        "list_runtime_guard_delivery_backups",
        lambda **_kwargs: [],
    )
    dialog = None
    try:
        for theme in ("command_center", "command_center_light"):
            qapp.setStyleSheet(load_stylesheet(theme))
            dialog = RuntimeGuardDeliveryRecoveryDialog(project_root=tmp_path)
            qtbot.addWidget(dialog)
            dialog.show()
            qapp.processEvents()
            qtbot.waitUntil(
                lambda current_dialog=dialog: current_dialog._list_thread is None,
                timeout=5000,
            )

            assert dialog.styleSheet() == ""
            assert dialog._backup_table.styleSheet() == ""
            assert dialog._audit_table.styleSheet() == ""
            assert dialog._restore_button.objectName() == "BtnDanger"
            assert dialog._backup_table.minimumHeight() >= 250
            assert dialog._audit_table.minimumHeight() >= 250
            dialog.close()
            qapp.processEvents()
            dialog = None
    finally:
        if dialog is not None:
            dialog.wait_for_workers()
            dialog.close()
        qapp.setStyleSheet(previous)
