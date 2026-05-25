from types import SimpleNamespace

from PySide6.QtWidgets import QTabWidget

from yolov8.gui.widgets import gui_defaults as gui_defaults_module
from yolov8.gui.widgets import deploy_page as deploy_page_module


class _GuiDefaultConfig:
    def __init__(self, defaults: dict):
        self._data = {"gui": {"defaults": defaults}}

    def get(self, key: str, default=None):
        value = self._data
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value


def test_deploy_page_uses_extracted_helpers_and_sections(qtbot, monkeypatch):
    monkeypatch.setattr(
        gui_defaults_module,
        "get_config_manager",
        lambda: _GuiDefaultConfig(
            {
                "deploy": {
                    "platform": "jetson",
                    "export_onnx_enabled": False,
                    "trt_fp16_enabled": False,
                    "benchmark_runs": 77,
                    "restore_config_enabled": False,
                    "restore_ops_enabled": True,
                    "restore_weights_enabled": False,
                },
            }
        ),
    )

    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)

    tabs = page.findChild(QTabWidget, "PageTab")
    assert page is not None
    assert tabs is not None
    assert tabs.count() == 3
    assert deploy_page_module._DeployThread.__module__.endswith(
        "deploy_page_helpers"
    )
    assert deploy_page_module._FieldPackageThread.__module__.endswith(
        "deploy_page_helpers"
    )
    assert deploy_page_module._TRTTuneThread.__module__.endswith(
        "deploy_page_helpers"
    )
    assert deploy_page_module._MidasExportThread.__module__.endswith(
        "deploy_page_helpers"
    )
    assert page._build_ui.__module__.endswith("deploy_page_sections")
    assert page._build_deploy_tab.__module__.endswith("deploy_page_sections")
    assert page._build_trt_tab.__module__.endswith("deploy_page_sections")
    assert page._build_upgrade_tab.__module__.endswith("deploy_page_sections")
    assert page._platform_combo.currentData() == "jetson"
    assert page._onnx_chk.isChecked() is False
    assert page._fp16_chk2.isChecked() is False
    assert page._runs_spin.value() == 77
    assert page._restore_config_chk.isChecked() is False
    assert page._restore_ops_chk.isChecked() is True
    assert page._restore_weights_chk.isChecked() is False
    assert page._btn_field_package.text() == "生成现场交付包"


def test_deploy_page_trt_done_updates_summary(qtbot, monkeypatch):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        deploy_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page._on_trt_done(
        {
            "precision": "fp16",
            "workspace_gb": 2,
            "fps": 123.4,
            "avg_latency_ms": 8.76,
            "engine_size_mb": 45.6,
        }
    )

    assert "fp16" in page._trt_result_lbl.text()
    assert "123.4 FPS" in page._trt_result_lbl.text()
    assert notifications[-1][1] == "OK"


def test_deploy_page_site_backup_and_restore(qtbot, monkeypatch):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        deploy_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    class _Backup:
        backup_id = "site_backup_1"
        backup_dir = "runs/site_backups/site_backup_1"
        zip_path = "runs/site_backups/site_backup_1.zip"
        ops_files = ["camera_inference_policies.json", "training_schedule_center.json"]
        signature = "abc123"
        file_count = 3
        total_bytes = 2048

    monkeypatch.setattr(
        deploy_page_module,
        "create_site_backup_package",
        lambda note="": _Backup(),
    )
    monkeypatch.setattr(
        deploy_page_module,
        "restore_site_backup_package",
        lambda backup_dir, restore_weights=True, restore_modules=None: {
            "backup_id": "site_backup_1",
            "restored": ["config.yaml", "ops_center/camera_inference_policies.json"],
            "modules": list(restore_modules or []),
            "signature": "abc123",
        },
    )
    monkeypatch.setattr(
        deploy_page_module,
        "verify_site_backup_package",
        lambda backup_dir: {"ok": True, "signature": "abc123", "file_count": 3, "issues": []},
    )
    monkeypatch.setattr(
        deploy_page_module,
        "preview_site_backup_restore",
        lambda backup_dir: SimpleNamespace(
            backup_id="site_backup_1",
            integrity_ok=True,
            signature="abc123",
            available_modules=["config", "ops"],
            restorable_items=["config.yaml", "ops_center/camera_inference_policies.json"],
            issues=[],
        ),
    )
    monkeypatch.setattr(
        deploy_page_module,
        "run_operation_gate_check",
        lambda *args, **kwargs: SimpleNamespace(allowed=True, issues=[], suggestions=[], report_path="runs/gate.md"),
    )

    page._on_create_site_backup()
    page._restore_backup_dir = "runs/site_backups/site_backup_1"
    page._on_verify_site_backup()
    assert "站点备份完整性校验" in page._upgrade_log.toPlainText()
    page._on_preview_site_restore()
    assert "站点恢复防误预览" in page._upgrade_log.toPlainText()
    page._on_restore_site_backup()

    log_text = page._upgrade_log.toPlainText()
    assert "站点恢复完成" in log_text
    assert "config.yaml" in log_text
    assert "恢复模块" in log_text
    assert notifications[-1] == ("站点级配置已恢复", "OK")


def test_deploy_page_blocks_restore_when_gate_fails(qtbot, monkeypatch):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)
    notifications = []
    monkeypatch.setattr(
        deploy_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    monkeypatch.setattr(
        deploy_page_module,
        "run_operation_gate_check",
        lambda *args, **kwargs: SimpleNamespace(
            allowed=False,
            issues=["备份完整性校验未通过"],
            suggestions=["请先重新生成备份"],
            report_path="runs/ops_center/gate/site_restore.md",
        ),
    )
    page._restore_backup_dir = "runs/site_backups/site_backup_1"
    page._restore_config_chk.setChecked(True)
    page._restore_weights_chk.setChecked(False)
    page._restore_ops_chk.setChecked(False)

    page._on_restore_site_backup()

    assert "站点恢复门禁未通过" in page._upgrade_log.toPlainText()
    assert page._upgrade_result_lbl.text() == "站点恢复已被门禁阻止"
    assert notifications[-1] == ("站点恢复门禁未通过，请先处理健康异常或备份问题", "WARN")


def test_deploy_page_upgrade_assistant_updates_panel(qtbot, monkeypatch):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        deploy_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    monkeypatch.setattr(
        deploy_page_module,
        "resolve_latest_field_delivery_package",
        lambda: "runs/deploy/field_delivery/site_pkg",
    )

    class _Result:
        is_ready = True
        checked_at = "2026-04-21 12:00:00"
        package_dir = "runs/deploy/field_delivery/site_pkg"
        manifest_path = "runs/deploy/field_delivery/site_pkg/manifest.json"
        package_model = "yolov8/weights/site_best.pt"
        current_default_model = "yolov8/weights/base.pt"
        issues = ["检测到模型版本差异"]
        suggestions = ["建议先同步默认模型后再执行升级"]
        config_diff = ["prediction.model_path: base.pt -> site_best.pt"]
        report_path = "runs/deploy/field_delivery/site_pkg/upgrade_report.md"

    monkeypatch.setattr(
        deploy_page_module,
        "run_field_upgrade_assistant",
        lambda package_dir=None, current_model_path=None: _Result(),
    )

    page._on_run_upgrade_assistant()

    assert "可执行升级" in page._upgrade_result_lbl.text()
    assert "配置差异" in page._upgrade_log.toPlainText()
    assert "同步默认模型" in page._upgrade_log.toPlainText()
    assert notifications[-1][1] == "OK"
