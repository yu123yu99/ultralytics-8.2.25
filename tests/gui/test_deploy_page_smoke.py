import logging
from pathlib import Path
from types import SimpleNamespace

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


def test_deploy_page_upgrade_exception_feedback_uses_configured_preview_and_duration(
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
    monkeypatch.setattr(
        deploy_page_module,
        "run_field_upgrade_assistant",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("abcdefghij")),
    )

    page._on_run_upgrade_assistant()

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


def test_deploy_thread_forwards_backend_failure_reason(monkeypatch):
    from yolov8.config import config_utils
    from yolov8.deployment import deployer as deployer_module

    class _Config:
        def set(self, *_args, **_kwargs):
            return None

        def save(self):
            return None

    class _FailingDeployer:
        def __init__(self, *_args, **_kwargs):
            return None

        def deploy(self, model_path=None, run_benchmark=False):
            return {
                "status": "failed",
                "artifact_path": "",
                "size_mb": 0.0,
                "error": "TensorRT export failed: missing engine",
            }

    monkeypatch.setattr(config_utils, "GUIConfigManager", lambda: _Config())
    monkeypatch.setattr(deployer_module, "UnifiedEdgeDeployer", _FailingDeployer)

    thread = deploy_page_module._DeployThread(
        model_path="model.pt",
        platform="edge",
        use_onnx=True,
        use_trt=True,
        use_fp16=True,
        run_benchmark=False,
    )
    errors = []
    finished = []
    thread.error_occurred.connect(errors.append)
    thread.finished_ok.connect(lambda *_args: finished.append(True))

    thread.run()

    assert not finished
    assert errors == ["TensorRT export failed: missing engine"]


def test_deploy_thread_passes_run_benchmark_to_backend(monkeypatch, tmp_path):
    from yolov8.config import config_utils
    from yolov8.deployment import deployer as deployer_module

    package_dir = tmp_path / "package"
    package_dir.mkdir()
    run_benchmark_values = []

    class _Config:
        def get(self, key, default=None):
            if key == "deployment.validate_after_deploy":
                return False
            return default

        def set(self, *_args, **_kwargs):
            return None

        def save(self):
            return None

    class _SuccessfulDeployer:
        def __init__(self, *_args, **_kwargs):
            return None

        def deploy(self, model_path=None, run_benchmark=False):
            run_benchmark_values.append(run_benchmark)
            return {
                "status": "success",
                "artifact_path": str(package_dir),
                "size_mb": 1.0,
            }

    monkeypatch.setattr(config_utils, "GUIConfigManager", lambda: _Config())
    monkeypatch.setattr(deployer_module, "UnifiedEdgeDeployer", _SuccessfulDeployer)

    thread = deploy_page_module._DeployThread(
        model_path="model.pt",
        platform="edge",
        use_onnx=True,
        use_trt=False,
        use_fp16=False,
        run_benchmark=True,
    )

    thread.run()

    assert run_benchmark_values == [True]


def test_deploy_thread_removes_temporary_log_handlers(monkeypatch):
    from yolov8.config import config_utils
    from yolov8.deployment import deployer as deployer_module

    logger_names = (
        "yolov8.deployment.deployer",
        "yolov8.optimization.optimizer",
    )
    loggers = {name: logging.getLogger(name) for name in logger_names}
    original_handlers = {
        name: list(logger.handlers)
        for name, logger in loggers.items()
    }

    class _Config:
        def get(self, key, default=None):
            if key == "deployment.validate_after_deploy":
                return False
            return default

        def set(self, *_args, **_kwargs):
            return None

        def save(self):
            return None

    class _FailingDeployer:
        def __init__(self, *_args, **_kwargs):
            return None

        def deploy(self, model_path=None, run_benchmark=False):
            return {
                "status": "failed",
                "artifact_path": "",
                "size_mb": 0.0,
                "error": "expected failure",
            }

    monkeypatch.setattr(config_utils, "GUIConfigManager", lambda: _Config())
    monkeypatch.setattr(deployer_module, "UnifiedEdgeDeployer", _FailingDeployer)

    try:
        thread = deploy_page_module._DeployThread(
            model_path="model.pt",
            platform="edge",
            use_onnx=True,
            use_trt=False,
            use_fp16=False,
            run_benchmark=False,
        )
        thread.run()
        after_handlers = {
            name: list(logger.handlers)
            for name, logger in loggers.items()
        }
    finally:
        for name, logger in loggers.items():
            logger.handlers[:] = original_handlers[name]

    assert after_handlers == original_handlers


def test_deploy_thread_runs_packaged_verifier_and_emits_success(monkeypatch, tmp_path):
    from yolov8.config import config_utils
    from yolov8.deployment import deployer as deployer_module

    package_dir = tmp_path / "package"
    scripts_dir = package_dir / "scripts"
    scripts_dir.mkdir(parents=True)
    verifier = scripts_dir / "verify_deployment.py"
    verifier.write_text(
        "print('[OK] Config file parsed')\n"
        "print('[OK] ONNX Runtime found')\n",
        encoding="utf-8",
    )

    class _Config:
        def get(self, key, default=None):
            values = {
                "deployment.validate_after_deploy": True,
                "deployment.verify_process_timeout_sec": 5,
            }
            return values.get(key, default)

        def set(self, *_args, **_kwargs):
            return None

        def save(self):
            return None

    class _SuccessfulDeployer:
        def __init__(self, *_args, **_kwargs):
            return None

        def deploy(self, model_path=None, run_benchmark=False):
            return {
                "status": "success",
                "artifact_path": str(package_dir),
                "size_mb": 1.5,
            }

    monkeypatch.setattr(config_utils, "GUIConfigManager", lambda: _Config())
    monkeypatch.setattr(deployer_module, "UnifiedEdgeDeployer", _SuccessfulDeployer)

    thread = deploy_page_module._DeployThread(
        model_path="model.pt",
        platform="edge",
        use_onnx=True,
        use_trt=False,
        use_fp16=False,
        run_benchmark=False,
    )
    finished = []
    verifications = []
    errors = []
    thread.finished_ok.connect(lambda path, size_mb: finished.append((path, size_mb)))
    thread.verification_ready.connect(verifications.append)
    thread.error_occurred.connect(errors.append)

    thread.run()

    assert finished == [(str(package_dir), 1.5)]
    assert errors == []
    assert verifications
    assert verifications[0]["status"] == "success"
    assert verifications[0]["exit_code"] == 0
    assert "[OK] ONNX Runtime found" in verifications[0]["output"]


def test_deploy_thread_reports_packaged_verifier_failure_without_clearing_package(
    monkeypatch,
    tmp_path,
):
    from yolov8.config import config_utils
    from yolov8.deployment import deployer as deployer_module

    package_dir = tmp_path / "package"
    scripts_dir = package_dir / "scripts"
    scripts_dir.mkdir(parents=True)
    verifier = scripts_dir / "verify_deployment.py"
    verifier.write_text(
        "import sys\n"
        "print('[ERROR] TensorRT Runtime NOT FOUND')\n"
        "print('Install with: pip install tensorrt')\n"
        "sys.exit(7)\n",
        encoding="utf-8",
    )

    class _Config:
        def get(self, key, default=None):
            values = {
                "deployment.validate_after_deploy": True,
                "deployment.verify_process_timeout_sec": 5,
            }
            return values.get(key, default)

        def set(self, *_args, **_kwargs):
            return None

        def save(self):
            return None

    class _SuccessfulDeployer:
        def __init__(self, *_args, **_kwargs):
            return None

        def deploy(self, model_path=None, run_benchmark=False):
            return {
                "status": "success",
                "artifact_path": str(package_dir),
                "size_mb": 2.0,
            }

    monkeypatch.setattr(config_utils, "GUIConfigManager", lambda: _Config())
    monkeypatch.setattr(deployer_module, "UnifiedEdgeDeployer", _SuccessfulDeployer)

    thread = deploy_page_module._DeployThread(
        model_path="model.pt",
        platform="edge",
        use_onnx=True,
        use_trt=True,
        use_fp16=False,
        run_benchmark=False,
    )
    finished = []
    verifications = []
    errors = []
    thread.finished_ok.connect(lambda path, size_mb: finished.append((path, size_mb)))
    thread.verification_ready.connect(verifications.append)
    thread.error_occurred.connect(errors.append)

    thread.run()

    assert finished == [(str(package_dir), 2.0)]
    assert errors == []
    assert verifications[0]["status"] == "failed"
    assert verifications[0]["exit_code"] == 7
    assert "pip install tensorrt" in verifications[0]["output"]
    assert any(
        item["level"] == "fix" and "pip install tensorrt" in item["message"]
        for item in verifications[0]["checks"]
    )


def test_deploy_thread_reports_packaged_verifier_timeout(monkeypatch, tmp_path):
    from yolov8.config import config_utils
    from yolov8.deployment import deployer as deployer_module

    package_dir = tmp_path / "package"
    scripts_dir = package_dir / "scripts"
    scripts_dir.mkdir(parents=True)
    verifier = scripts_dir / "verify_deployment.py"
    verifier.write_text(
        "import time\n"
        "print('starting verifier')\n"
        "time.sleep(2)\n",
        encoding="utf-8",
    )

    class _Config:
        def get(self, key, default=None):
            values = {
                "deployment.validate_after_deploy": True,
                "deployment.verify_process_timeout_sec": 0.2,
            }
            return values.get(key, default)

        def set(self, *_args, **_kwargs):
            return None

        def save(self):
            return None

    class _SuccessfulDeployer:
        def __init__(self, *_args, **_kwargs):
            return None

        def deploy(self, model_path=None, run_benchmark=False):
            return {
                "status": "success",
                "artifact_path": str(package_dir),
                "size_mb": 2.0,
            }

    monkeypatch.setattr(config_utils, "GUIConfigManager", lambda: _Config())
    monkeypatch.setattr(deployer_module, "UnifiedEdgeDeployer", _SuccessfulDeployer)

    thread = deploy_page_module._DeployThread(
        model_path="model.pt",
        platform="edge",
        use_onnx=True,
        use_trt=False,
        use_fp16=False,
        run_benchmark=False,
    )
    verifications = []
    thread.verification_ready.connect(verifications.append)

    thread.run()

    assert verifications[0]["status"] == "timeout"
    assert "timed out" in verifications[0]["summary"]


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
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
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
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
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
