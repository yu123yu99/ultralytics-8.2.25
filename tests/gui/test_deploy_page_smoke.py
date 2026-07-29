from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QTabWidget

from yolov8.gui.widgets.control_metrics import ACTION_BUTTON_MIN_HEIGHT
from yolov8.gui.widgets import deploy_page as deploy_page_module
from yolov8.gui.widgets import gui_defaults as gui_defaults_module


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
    assert deploy_page_module._DeployThread.__module__.endswith("deploy_page_helpers")
    assert deploy_page_module._FieldPackageThread.__module__.endswith("deploy_page_helpers")
    assert deploy_page_module._TRTTuneThread.__module__.endswith("deploy_page_helpers")
    assert deploy_page_module._MidasExportThread.__module__.endswith("deploy_page_helpers")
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
    for button in (
        page._btn_deploy,
        page._btn_midas,
        page._btn_field_package,
        page._btn_open_deploy_package,
        page._btn_trt,
        page._btn_upgrade,
        page._btn_site_backup,
        page._btn_choose_restore,
        page._btn_verify_restore,
        page._btn_preview_restore,
        page._btn_site_restore,
    ):
        assert button.minimumHeight() >= ACTION_BUTTON_MIN_HEIGHT


def test_deploy_page_shutdown_uses_one_budget_and_releases_all_threads(qtbot):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)

    class _FakeThread:
        def __init__(self):
            self.running = True
            self.stop_requested = False
            self.deleted = False

        def isRunning(self):
            return self.running

        def request_stop(self):
            self.stop_requested = True

        def wait(self, _timeout_ms):
            self.running = False
            return True

        def deleteLater(self):
            self.deleted = True

    attr_names = (
        "_deploy_thread",
        "_trt_thread",
        "_midas_thread",
        "_field_package_thread",
        "_ops_thread",
    )
    threads = []
    for attr_name in attr_names:
        thread = _FakeThread()
        threads.append(thread)
        setattr(page, attr_name, thread)

    assert page.shutdown_background_tasks(timeout_ms=100) is True
    assert all(thread.stop_requested for thread in threads)
    assert all(thread.deleted for thread in threads)
    assert all(getattr(page, attr_name) is None for attr_name in attr_names)


def test_field_package_thread_reports_prestart_cancellation_separately():
    thread = deploy_page_module._FieldPackageThread("weights/demo.pt")
    cancelled = []
    results = []
    errors = []
    thread.cancelled.connect(lambda: cancelled.append(True))
    thread.finished_ok.connect(results.append)
    thread.error_occurred.connect(errors.append)

    thread.request_stop()
    thread.run()

    assert cancelled == [True]
    assert results == []
    assert errors == []


@pytest.mark.parametrize(
    ("thread_attr", "button_attr", "handler_name"),
    [
        ("_deploy_thread", "_btn_deploy", "_on_deploy"),
        ("_midas_thread", "_btn_midas", "_on_export_midas"),
        ("_field_package_thread", "_btn_field_package", "_on_field_package"),
        ("_trt_thread", "_btn_trt", "_on_trt_tune"),
    ],
)
def test_running_deploy_actions_are_clickable_cancellation_controls(
    qtbot,
    monkeypatch,
    thread_attr,
    button_attr,
    handler_name,
):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)
    notifications = []
    monkeypatch.setattr(
        deploy_page_module,
        "_show_deploy_toast",
        lambda message, level, *_args: notifications.append((message, level)),
    )

    class RunningThread:
        stopped = False

        def isRunning(self):
            return True

        def request_stop(self):
            self.stopped = True

    thread = RunningThread()
    setattr(page, thread_attr, thread)

    getattr(page, handler_name)()

    assert thread.stopped is True
    assert getattr(page, button_attr).isEnabled() is False
    assert "取消" in getattr(page, button_attr).text()
    assert notifications[-1][1] == "INFO"
    setattr(page, thread_attr, None)


@pytest.mark.parametrize(
    ("kind", "button_attr", "handler_name"),
    [
        ("upgrade_assistant", "_btn_upgrade", "_on_run_upgrade_assistant"),
        ("site_backup", "_btn_site_backup", "_on_create_site_backup"),
        ("site_verify", "_btn_verify_restore", "_on_verify_site_backup"),
        ("site_preview", "_btn_preview_restore", "_on_preview_site_restore"),
        ("site_restore", "_btn_site_restore", "_on_restore_site_backup"),
    ],
)
def test_running_site_operations_are_clickable_cancellation_controls(
    qtbot,
    monkeypatch,
    kind,
    button_attr,
    handler_name,
):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)
    page._restore_backup_dir = "runs/site_backups/site_backup_1"
    page._restore_config_chk.setChecked(True)
    notifications = []
    monkeypatch.setattr(
        deploy_page_module,
        "_show_deploy_toast",
        lambda message, level, *_args: notifications.append((message, level)),
    )

    class RunningThread:
        _job_kind = kind
        stopped = False

        def isRunning(self):
            return True

        def request_stop(self):
            self.stopped = True

    thread = RunningThread()
    page._ops_thread = thread

    getattr(page, handler_name)()

    button = getattr(page, button_attr)
    assert thread.stopped is True
    assert button.isEnabled() is False
    assert "取消" in button.text()
    assert notifications[-1][1] == "INFO"
    page._ops_thread = None


def test_deploy_page_blocks_overlapping_gpu_or_package_jobs(
    qtbot,
    monkeypatch,
):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)
    notifications = []
    monkeypatch.setattr(
        deploy_page_module,
        "_show_deploy_toast",
        lambda message, level, *_args: notifications.append((message, level)),
    )

    class RunningThread:
        def isRunning(self):
            return True

    page._deploy_thread = RunningThread()

    page._on_export_midas()

    assert page._midas_thread is None
    assert notifications[-1] == ("请先结束当前正在运行的部署任务。", "WARN")
    page._deploy_thread = None


def test_deploy_page_trt_done_updates_summary(qtbot, monkeypatch):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        deploy_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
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


def test_deploy_page_error_updates_summary_and_allows_retry(qtbot, monkeypatch):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)

    monkeypatch.setattr(
        deploy_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: None,
    )

    page._btn_deploy.setEnabled(False)
    page._btn_deploy.setText("Running")
    page._on_deploy_error("OpenVINO Runtime NOT FOUND. Install with: pip install openvino")
    page._on_deploy_finished()

    assert "OpenVINO Runtime NOT FOUND" in page._deploy_status_lbl.text()
    assert "pip install openvino" in page._deploy_status_lbl.text()
    assert page._deploy_status_lbl.objectName() == "StatusErrorLabel"
    assert page._btn_deploy.isEnabled() is True
    assert page._btn_open_deploy_package.isEnabled() is False


def test_deploy_page_success_enables_open_package_button(qtbot, monkeypatch, tmp_path):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)

    notifications = []
    opened = []
    monkeypatch.setattr(
        deploy_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
    )
    monkeypatch.setattr(
        deploy_page_module,
        "open_path",
        lambda path, select=False: opened.append((path, select)),
    )

    package_dir = tmp_path / "deploy_package"
    package_dir.mkdir()

    page._on_deploy_done(str(package_dir), 1.25)
    page._on_deploy_finished()

    assert str(package_dir) in page._deploy_result_lbl.text()
    assert "Ready" in page._deploy_status_lbl.text()
    assert page._deploy_status_lbl.objectName() == "StatusSuccessLabel"
    assert page._btn_open_deploy_package.isEnabled() is True

    page._on_open_deploy_package()

    assert opened == [(package_dir, False)]
    assert notifications[-1][1] == "OK"


def test_deploy_page_feedback_uses_configured_preview_and_toast_duration(qtbot, monkeypatch):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)

    defaults = {
        "deploy_page.toast_error_message_max_chars": 4,
        "deploy_page.toast_error_duration_ms": 1400,
        "deploy_page.toast_success_duration_ms": 1200,
    }
    monkeypatch.setattr(
        deploy_page_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        deploy_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    page._on_deploy_error("abcdefghij")

    assert "abcdefghij" in page._deploy_log.toPlainText()
    assert notifications[-1][0].endswith("abcd...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400


def test_deploy_page_ops_error_feedback_uses_configured_preview_and_duration(
    qtbot, monkeypatch
):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)

    defaults = {
        "deploy_page.toast_error_message_max_chars": 4,
        "deploy_page.toast_error_duration_ms": 1400,
    }
    monkeypatch.setattr(
        deploy_page_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        deploy_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )
    page._on_deploy_ops_error("upgrade_assistant", "abcdefghij")

    assert "abcdefghij" in page._upgrade_log.toPlainText()
    assert notifications[-1][0].endswith("abcd...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400


def test_deploy_page_success_toast_uses_configured_duration(qtbot, monkeypatch, tmp_path):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)

    monkeypatch.setattr(
        deploy_page_module,
        "get_gui_int_default",
        lambda key: {"deploy_page.toast_success_duration_ms": 1200}[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        deploy_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    page._on_deploy_done(str(tmp_path / "deploy_package"), 1.25)

    assert notifications[-1][1] == "OK"
    assert notifications[-1][2] == 1200


def test_deploy_page_has_no_inline_error_preview_slices_or_direct_toasts():
    source = Path(deploy_page_module.__file__).read_text(encoding="utf-8")

    assert "error[:40]" not in source
    assert "summary[:40]" not in source
    for needle in (
        'f"打开混合集成沙盒失败: {exc}"',
        'f"升级助手执行失败: {exc}"',
        'f"站点备份失败: {exc}"',
        'f"备份校验失败: {exc}"',
        'f"恢复预览失败: {exc}"',
        'f"站点恢复失败: {exc}"',
        'f"MiDaS 导出失败: {error}"',
    ):
        assert needle not in source
    assert source.count("ToastNotification.show_message(") == 1


def test_deploy_page_open_package_selects_package_file(qtbot, monkeypatch, tmp_path):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)

    opened = []
    monkeypatch.setattr(
        deploy_page_module,
        "open_path",
        lambda path, select=False: opened.append((path, select)),
    )

    package_file = tmp_path / "deploy_package.zip"
    package_file.write_bytes(b"zip")
    page._deployed_package_path = str(package_file)

    page._on_open_deploy_package()

    assert opened == [(package_file, True)]


def test_deploy_page_open_package_without_result_reports_warning(qtbot, monkeypatch):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        deploy_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
    )

    page._deployed_package_path = ""
    page._on_open_deploy_package()

    assert page._deploy_status_lbl.objectName() == "StatusWarningLabel"
    assert "暂无可打开的部署包" in page._deploy_status_lbl.text()
    assert notifications[-1][1] == "WARN"


def test_deploy_page_open_package_failure_reports_error(qtbot, monkeypatch, tmp_path):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)

    package_dir = tmp_path / "deploy_package"
    package_dir.mkdir()
    page._deployed_package_path = str(package_dir)

    notifications = []
    monkeypatch.setattr(
        deploy_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
    )

    def _raise_open_error(*_args, **_kwargs):
        raise OSError("file manager denied")

    monkeypatch.setattr(deploy_page_module, "open_path", _raise_open_error)

    page._on_open_deploy_package()

    assert page._deploy_status_lbl.objectName() == "StatusErrorLabel"
    assert "打开部署包失败" in page._deploy_status_lbl.text()
    assert "file manager denied" in page._deploy_status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_deploy_page_verification_result_updates_status(qtbot, monkeypatch):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        deploy_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
    )

    page._on_deploy_verification(
        {
            "status": "failed",
            "exit_code": 1,
            "output": "[ERROR] ONNX Runtime NOT FOUND\nInstall with: pip install onnxruntime",
            "script": "D:/pkg/scripts/verify_deployment.py",
        }
    )

    assert "Verification failed" in page._deploy_status_lbl.text()
    assert "pip install onnxruntime" in page._deploy_log.toPlainText()
    assert page._deploy_status_lbl.objectName() == "StatusErrorLabel"
    assert notifications[-1][1] == "ERROR"


@pytest.mark.parametrize(
    ("verification_status", "expected_text", "expected_object_name"),
    [
        ("success", "Verified", "StatusSuccessLabel"),
        ("failed", "Verification failed", "StatusErrorLabel"),
    ],
)
def test_deploy_done_does_not_overwrite_prior_verification_status(
    qtbot,
    monkeypatch,
    tmp_path,
    verification_status,
    expected_text,
    expected_object_name,
):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)
    notifications = []
    monkeypatch.setattr(
        deploy_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: notifications.append(
            (message, level)
        ),
    )
    package_dir = tmp_path / "package"
    package_dir.mkdir()

    page._on_deploy_verification(
        {
            "status": verification_status,
            "summary": "runtime verification",
            "output": "",
            "checks": [],
        }
    )
    verification_notification_count = len(notifications)
    page._on_deploy_done(str(package_dir), 1.25)

    assert expected_text in page._deploy_status_lbl.text()
    assert page._deploy_status_lbl.objectName() == expected_object_name
    assert len(notifications) == verification_notification_count
    assert page._btn_open_deploy_package.isEnabled() is True


def test_deploy_page_verification_result_populates_checklist(qtbot, monkeypatch):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)

    monkeypatch.setattr(
        deploy_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: None,
    )

    page._on_deploy_verification(
        {
            "status": "failed",
            "summary": "[ERROR] ONNX Runtime NOT FOUND",
            "checks": [
                {"level": "ok", "message": "[OK] Config file parsed"},
                {"level": "error", "message": "[ERROR] ONNX Runtime NOT FOUND"},
                {"level": "fix", "message": "Install with: pip install onnxruntime"},
            ],
            "output": "",
        }
    )

    items = [
        page._deploy_verification_list.item(index).text()
        for index in range(page._deploy_verification_list.count())
    ]

    assert page._deploy_verification_list.isHidden() is False
    assert items == [
        "[OK] Config file parsed",
        "[ERROR] ONNX Runtime NOT FOUND",
        "[FIX] Install with: pip install onnxruntime",
    ]


def test_deploy_error_preserves_verification_diagnostics(qtbot, monkeypatch):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)
    monkeypatch.setattr(
        deploy_page_module.ToastNotification,
        "show_message",
        lambda *_args, **_kwargs: None,
    )
    verification = {
        "status": "failed",
        "summary": "[ERROR] runtime missing",
        "checks": [
            {"level": "error", "message": "[ERROR] runtime missing"},
            {"level": "fix", "message": "Install with: pip install runtime"},
        ],
        "output": "",
    }

    page._on_deploy_verification(verification)
    page._on_deploy_error("deployment verification failed")

    assert page._last_deploy_verification == verification
    assert page._deploy_verification_list.count() == 2
    assert "deployment verification failed" in page._deploy_result_lbl.text()


def test_late_deploy_cancellation_retains_completed_package(qtbot, tmp_path):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)
    package = tmp_path / "edge_package"
    package.mkdir()

    page._on_deploy_cancelled(str(package))

    assert page._deployed_package_path == str(package)
    assert page._btn_open_deploy_package.isEnabled() is True
    assert "已保留" in page._deploy_status_lbl.text()


def test_deploy_page_site_backup_and_restore(qtbot, monkeypatch):
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        deploy_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
    )

    class _Backup:
        backup_id = "site_backup_1"
        backup_dir = "runs/site_backups/site_backup_1"
        zip_path = "runs/site_backups/site_backup_1.zip"
        ops_files = ["camera_inference_policies.json", "training_schedule_center.json"]
        signature = "abc123"
        file_count = 3
        total_bytes = 2048

    page._on_deploy_ops_done("site_backup", _Backup())
    page._on_deploy_ops_done(
        "site_verify",
        {"ok": True, "signature": "abc123", "file_count": 3, "issues": []},
    )
    assert "站点备份完整性校验" in page._upgrade_log.toPlainText()
    page._on_deploy_ops_done(
        "site_preview",
        SimpleNamespace(
            backup_id="site_backup_1",
            integrity_ok=True,
            signature="abc123",
            available_modules=["config", "ops"],
            restorable_items=["config.yaml", "ops_center/camera_inference_policies.json"],
            issues=[],
        ),
    )
    assert "站点恢复防误预览" in page._upgrade_log.toPlainText()
    page._on_deploy_ops_done(
        "site_restore",
        {
            "status": "restored",
            "result": {
                "backup_id": "site_backup_1",
                "restored": [
                    "config.yaml",
                    "ops_center/camera_inference_policies.json",
                ],
                "modules": ["config", "ops"],
                "signature": "abc123",
            },
        },
    )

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
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
    )
    page._on_deploy_ops_done(
        "site_restore",
        {
            "status": "blocked",
            "gate": {
                "issues": ["备份完整性校验未通过"],
                "suggestions": ["请先重新生成备份"],
            },
        },
    )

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
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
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

    page._on_deploy_ops_done("upgrade_assistant", _Result())

    assert "可执行升级" in page._upgrade_result_lbl.text()
    assert "配置差异" in page._upgrade_log.toPlainText()
    assert "同步默认模型" in page._upgrade_log.toPlainText()
    assert notifications[-1][1] == "OK"
