from pathlib import Path
from types import SimpleNamespace

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets import project_health_page as health_page_module
from yolov8.gui.widgets import project_health_page_checks as health_checks_module
from yolov8.gui.widgets import project_health_page_helpers as health_helpers_module
from yolov8.gui.widgets.project_health_page_installers import DepthModelInstallResult
from yolov8.gui.widgets.nav_bar import NavBar
from yolov8.utils.model_artifacts import HistoricalTrainingArchiveResult


def _stub_results():
    return [
        health_helpers_module.HealthCheckResult(
            "Python 环境",
            health_checks_module.STATUS_OK,
            "解释器可用",
        ),
        health_helpers_module.HealthCheckResult(
            "CUDA 状态",
            health_checks_module.STATUS_WARN,
            "未检测到 CUDA",
            "如需 GPU 推理，请检查驱动。",
        ),
    ]


class _SupportProfileStub:
    def __init__(
        self,
        version: str,
        task_label: str,
        enabled: set[str],
        reason: str = "",
        notes=None,
        family: str | None = None,
        task_type: str | None = None,
    ):
        self.family = family or version.strip().lower().replace("/", "_")
        self.version = version
        self.task_type = task_type or {
            "目标检测": "detect",
            "图像分类": "classify",
            "图像分割": "segment",
            "姿态估计": "pose",
            "旋转框": "obb",
        }.get(task_label, "")
        self.task_label = task_label
        self._enabled = set(enabled)
        self._reason = reason
        self.notes = list(notes or [])

    def capability_enabled(self, capability: str) -> bool:
        return capability in self._enabled

    def capability_reason(self, capability: str) -> str:
        return "" if capability in self._enabled else self._reason


def test_project_health_page_uses_extracted_helpers_and_sections(qtbot, monkeypatch):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )

    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)

    assert page is not None
    assert health_checks_module.HealthCheckResult.__module__.endswith(
        "project_health_page_checks"
    )
    assert health_helpers_module.status_to_color(health_checks_module.STATUS_OK) == "#10B981"
    assert page._build_ui.__module__.endswith("project_health_page_sections")
    assert page._build_result_table.__module__.endswith("project_health_page_sections")
    assert page._diagnostic_tabs.count() == 4
    assert page._diagnostic_tabs.tabText(0) == "诊断总览"
    assert page._diagnostic_tabs.tabText(1) == "YOLO 能力"
    assert page._more_actions_btn.text() == "更多操作"
    assert [action.text() for action in page._more_actions_menu.actions()] == [
        "复制诊断摘要",
        "导出报告",
        "导出 YOLO 支持报告",
        "GUI 中文化巡检",
        "一页验收报告",
        "归档历史模型",
    ]
    assert page._check_table.rowCount() == 2
    assert page._check_table.item(0, 0).text() == "Python 环境"
    assert page._check_table.item(0, 1).text() == "正常"
    assert page._check_table.item(1, 1).text() == "提醒"
    assert page._warn_value_lbl.text() == "1"


def test_project_health_page_applies_dark_theme_to_tab_content(qtbot, monkeypatch):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )

    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)

    first_tab = page._diagnostic_tabs.widget(0)
    assert page.objectName() == "ProjectHealthPage"
    assert health_helpers_module.PAGE_STYLE in page.styleSheet()
    assert first_tab.objectName() == "HealthTabScroll"
    assert first_tab.widget().objectName() == "HealthTabContent"


def test_project_health_page_copy_summary_uses_chinese_text(qtbot, monkeypatch):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)

    page._copy_summary()

    assert "项目健康诊断报告" in page._format_summary()
    assert notifications[-1] == ("诊断摘要已复制到剪贴板", "OK")


def test_project_health_page_support_matrix_visible_in_main_panel(qtbot, monkeypatch):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "build_yolo_support_matrix",
        lambda: [
            _SupportProfileStub(
                "YOLO26",
                "目标检测",
                {"train", "validate", "predict", "track", "export", "report", "leaderboard", "ab_test", "release"},
            ),
            _SupportProfileStub(
                "YOLOv4/Darknet",
                "目标检测",
                {"train", "validate", "report", "leaderboard"},
                reason="当前运行时缺少统一推理/导出桥接。",
            ),
        ],
    )

    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)

    assert page._support_table.rowCount() == 2
    assert page._support_table.columnCount() == 12
    assert page._support_table.item(0, 0).text() == "YOLO26"
    assert page._support_table.item(0, 2).text() == "支持"
    assert page._support_table.item(1, 4).text() == "灰置"
    assert "已纳入 2 个家族/任务条目" in page._support_summary_lbl.text()


def test_project_health_page_ecosystem_capability_smoke_visible_in_main_panel(qtbot, monkeypatch):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )

    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)

    page._on_ecosystem_capability_smoke_done(
        [
            SimpleNamespace(
                display_name="YOLOX",
                predict_enabled=True,
                predict_count=3,
                predict_reason="",
                track_enabled=True,
                track_ids=[1, 2],
                track_reason="",
                export_enabled=True,
                export_format="onnx",
                export_output_path="D:/tmp/yolox.onnx",
                export_reason="",
            ),
            SimpleNamespace(
                display_name="PP-YOLOE",
                predict_enabled=True,
                predict_count=2,
                predict_reason="",
                track_enabled=True,
                track_ids=[],
                track_reason="",
                export_enabled=False,
                export_format="onnx",
                export_output_path="",
                export_reason="paddle2onnx ABI 不兼容",
            ),
        ]
    )

    assert page._support_smoke_table.rowCount() == 2
    assert page._support_smoke_table.columnCount() == 5
    assert page._support_smoke_table.item(0, 0).text() == "YOLOX"
    assert page._support_smoke_table.item(0, 1).text() == "通过(3)"
    assert page._support_smoke_table.item(0, 2).text() == "通过(2)"
    assert page._support_smoke_table.item(1, 3).text() == "灰置"
    assert "已完成 2 个外部生态家族的能力 Smoke" in page._support_smoke_summary_lbl.text()


def test_project_health_page_runs_field_diagnostics(qtbot, monkeypatch):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "collect_field_diagnostics",
        lambda project_root=None: [
            health_helpers_module.HealthCheckResult("摄像头", health_checks_module.STATUS_OK, "摄像头可用"),
            health_helpers_module.HealthCheckResult("模型文件", health_checks_module.STATUS_WARN, "模型路径需要确认", "请到模型库设置默认模型"),
        ],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage()
    qtbot.addWidget(page)

    assert page._field_check_btn.text() == "一键实机自检"
    page._run_field_diagnostics()
    qtbot.waitUntil(
        lambda: page._field_diagnostics_thread is None and bool(notifications),
        timeout=5000,
    )

    assert page._check_table.rowCount() == 2
    assert page._check_table.item(0, 0).text() == "摄像头"
    assert page._check_table.item(1, 0).text() == "模型文件"
    assert page._warn_value_lbl.text() == "1"
    assert notifications[-1] == ("一键实机自检完成，有 1 项提醒", "WARN")


def test_project_health_page_export_report_writes_markdown(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._export_report()

    report_files = list((tmp_path / "runs" / "reports" / "health").glob("project_health_*.md"))
    assert len(report_files) == 1
    report_text = report_files[0].read_text(encoding="utf-8")
    assert "项目健康诊断报告" in report_text
    assert "Python 环境" in report_text
    assert notifications[-1][1] == "OK"


def test_project_health_page_exports_yolo_support_report(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "build_yolo_support_matrix",
        lambda: [
            _SupportProfileStub(
                "YOLO26",
                "目标检测",
                {"train", "validate", "predict", "track", "export", "report", "leaderboard", "ab_test", "release"},
            )
        ],
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page._ecosystem_smoke_results = [
        SimpleNamespace(
            display_name="YOLOX",
            predict_enabled=True,
            predict_count=2,
            predict_reason="",
            track_enabled=False,
            track_ids=[],
            track_reason="跟踪未放开",
            export_enabled=True,
            export_format="onnx",
            export_output_path="D:/tmp/yolox.onnx",
            export_reason="",
        )
    ]

    page._export_yolo_support_report()

    report_files = list((tmp_path / "runs" / "reports" / "support").glob("yolo_support_*.md"))
    assert len(report_files) == 1
    report_text = report_files[0].read_text(encoding="utf-8")
    assert "YOLO 支持现状报告" in report_text
    assert "当前机器 YOLOv4+ 支持清单" in report_text
    assert "YOLOX" in report_text
    assert "YOLO26" in page._detail_text.toPlainText()
    assert notifications[-1][1] == "OK"


def test_project_health_page_read_markdown_report_failure_uses_readable_chinese(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    result = page._read_markdown_report(tmp_path / "missing.md", "YOLO 支持报告")

    assert result is None
    assert notifications[-1][0].startswith("YOLO 支持报告读取失败: ")
    assert notifications[-1][1] == "ERROR"


def test_project_health_page_runs_gui_localization_and_acceptance_reports(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    monkeypatch.setattr(
        health_page_module,
        "run_gui_localization_audit",
        lambda project_root=None: type(
            "Report",
            (),
            {
                "markdown_path": str(tmp_path / "gui_i18n.md"),
                "issue_count": 1,
            },
        )(),
    )
    monkeypatch.setattr(
        health_page_module,
        "export_field_acceptance_report",
        lambda project_root=None: type(
            "Report",
            (),
            {
                "markdown_path": str(tmp_path / "acceptance.md"),
            },
        )(),
    )
    (tmp_path / "gui_i18n.md").write_text("# GUI 中文化自动巡检报告\n", encoding="utf-8")
    (tmp_path / "acceptance.md").write_text("# 现场运行一页交付验收报告\n", encoding="utf-8")
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._gui_i18n_btn.text() == "GUI 中文化巡检"
    assert page._acceptance_btn.text() == "一页验收报告"
    page._run_gui_localization_audit()
    assert "GUI 中文化自动巡检报告" in page._detail_text.toPlainText()
    assert notifications[-1] == ("GUI 中文化巡检完成：1 项需复核", "WARN")
    page._export_field_acceptance_report()
    assert "现场运行一页交付验收报告" in page._detail_text.toPlainText()
    assert notifications[-1] == ("现场运行一页交付验收报告已导出", "OK")


def test_project_health_page_acceptance_center_and_gui_fix_assistant(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    acceptance_md = tmp_path / "acceptance.md"
    acceptance_pdf = tmp_path / "acceptance.pdf"
    acceptance_html = tmp_path / "acceptance.html"
    acceptance_json = tmp_path / "acceptance.json"
    acceptance_md.write_text("# 验收报告\n", encoding="utf-8")
    acceptance_pdf.write_text("pdf", encoding="utf-8")
    acceptance_html.write_text("<html></html>", encoding="utf-8")
    acceptance_json.write_text("{}", encoding="utf-8")
    report = SimpleNamespace(
        report_id="acceptance_1",
        generated_at="2026-04-21 12:00:00",
        markdown_path=str(acceptance_md),
        html_path=str(acceptance_html),
        pdf_path=str(acceptance_pdf),
        json_path=str(acceptance_json),
        summary="现场通过",
        signature_status="待签字",
        signed_by="",
        note="",
        archived=False,
    )
    candidate = SimpleNamespace(
        candidate_id="fix_1",
        file_path="yolov8/gui/widgets/sample_page.py",
        line_no=12,
        source_text="Start Export",
        suggested_text="开始导出",
        english_terms=["Start", "Export"],
        confidence=0.95,
        applied=False,
    )
    monkeypatch.setattr(health_page_module, "list_field_acceptance_reports", lambda project_root=None: [report])
    monkeypatch.setattr(
        health_page_module,
        "build_field_acceptance_report_preview",
        lambda record: f"验收报告中心\n签字状态：{record.signature_status}\n签字人：{record.signed_by or '-'}",
    )
    monkeypatch.setattr(
        health_page_module,
        "update_field_acceptance_report",
        lambda report_id, **kwargs: SimpleNamespace(**(report.__dict__ | {
            "signature_status": kwargs.get("signature_status", report.signature_status),
            "signed_by": kwargs.get("signed_by", report.signed_by),
            "note": kwargs.get("note", report.note),
        })),
    )
    monkeypatch.setattr(
        health_page_module,
        "archive_field_acceptance_report",
        lambda report_id, project_root=None: SimpleNamespace(**(report.__dict__ | {"archived": True})),
    )
    monkeypatch.setattr(health_page_module, "list_gui_localization_fix_candidates", lambda project_root=None: [candidate])
    monkeypatch.setattr(health_page_module, "build_gui_localization_fix_candidates", lambda project_root=None: [candidate])
    monkeypatch.setattr(
        health_page_module,
        "apply_gui_localization_fix_candidates",
        lambda project_root=None, candidate_ids=None: [SimpleNamespace(**(candidate.__dict__ | {"applied": True}))],
    )
    opened_dirs = []
    monkeypatch.setattr(
        health_page_module.QDesktopServices,
        "openUrl",
        lambda url: opened_dirs.append(url.toLocalFile()) or True,
    )
    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._acceptance_center_combo.count() == 1
    page._load_selected_acceptance_report()
    assert "验收报告中心" in page._detail_text.toPlainText()

    page._acceptance_signature_combo.setCurrentIndex(page._acceptance_signature_combo.findData("已签字"))
    page._acceptance_signer_edit.setText("现场负责人")
    page._acceptance_note_edit.setText("现场验收通过")
    page._save_acceptance_report_meta()
    assert notifications[-1] == ("验收报告签字与备注已保存", "OK")

    page._export_selected_acceptance_pdf()
    assert Path(opened_dirs[-1]) == tmp_path

    page._archive_selected_acceptance_report()
    assert notifications[-1] == ("验收报告已归档", "OK")

    page._preview_selected_gui_fix()
    assert "开始导出" in page._detail_text.toPlainText()
    page._apply_selected_gui_fix()
    assert notifications[-1] == ("中文化修复已写回源码", "OK")


def test_project_health_page_repair_config_path_updates_config(qtbot, monkeypatch, tmp_path):
    (tmp_path / "yolov8").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "pytest.ini").write_text("[pytest]\nqt_api = pyside6\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[tool.black]\nline-length = 120\n", encoding="utf-8")
    (tmp_path / "logs").mkdir()
    (tmp_path / "runs").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "config.yaml").write_text(
        """
gui:
  language: zh_CN
vision:
  depth:
    model_path: models/missing_midas.pt
""".strip(),
        encoding="utf-8",
    )
    selected_model = tmp_path / "yolov8" / "weights" / "midas_v31.pt"
    selected_model.parent.mkdir(parents=True)
    selected_model.write_text("stub", encoding="utf-8")

    notifications = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    monkeypatch.setattr(
        health_page_module.QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (str(selected_model), "模型文件 (*.pt)"),
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._repair_combo.count() == 1
    assert "深度模型" in page._repair_combo.currentText()

    page._on_repair_config_path()

    config_text = (tmp_path / "config.yaml").read_text(encoding="utf-8")
    assert "model_path: yolov8/weights/midas_v31.pt" in config_text
    assert notifications[-1] == ("深度模型路径已更新: yolov8/weights/midas_v31.pt", "OK")
    assert page._repair_combo.count() == 0


def test_project_health_page_installs_depth_model_from_repair_panel(qtbot, monkeypatch, tmp_path):
    (tmp_path / "yolov8").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "pytest.ini").write_text("[pytest]\nqt_api = pyside6\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[tool.black]\nline-length = 120\n", encoding="utf-8")
    (tmp_path / "logs").mkdir()
    (tmp_path / "runs").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "config.yaml").write_text(
        """
vision:
  depth:
    model_path: models/missing_midas.pt
""".strip(),
        encoding="utf-8",
    )
    notifications = []
    install_calls = []

    def fake_install_depth_model(project_root=None, target_path=None):
        install_calls.append((project_root, Path(target_path)))
        installed_model = tmp_path / "yolov8" / "weights" / "midas_v21_small_256.pt"
        installed_model.parent.mkdir(parents=True)
        installed_model.write_text("stub", encoding="utf-8")
        stored_path = health_checks_module.repair_config_path(
            "vision.depth.model_path",
            installed_model,
            tmp_path,
        )
        return DepthModelInstallResult(
            success=True,
            message=f"深度模型已安装并写回配置：{stored_path}",
            target_path=installed_model,
            source_path=installed_model,
            stored_path=stored_path,
        )

    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    monkeypatch.setattr(health_page_module, "install_depth_model", fake_install_depth_model)

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._repair_install_depth_btn.text() == "下载/安装深度模型"
    assert page._repair_install_depth_btn.isEnabled() is True

    page._on_install_depth_model()
    qtbot.waitUntil(
        lambda: page._depth_install_thread is None and bool(notifications),
        timeout=5000,
    )

    assert install_calls == [(tmp_path, tmp_path / "models" / "missing_midas.pt")]
    assert notifications[-1] == ("深度模型已安装并写回配置：yolov8/weights/midas_v21_small_256.pt", "OK")
    assert "model_path: yolov8/weights/midas_v21_small_256.pt" in (tmp_path / "config.yaml").read_text(
        encoding="utf-8"
    )
    assert page._repair_combo.count() == 0


def test_project_health_page_repair_helpers_copy_create_and_open(qtbot, monkeypatch, tmp_path):
    (tmp_path / "yolov8").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "pytest.ini").write_text("[pytest]\nqt_api = pyside6\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[tool.black]\nline-length = 120\n", encoding="utf-8")
    (tmp_path / "logs").mkdir()
    (tmp_path / "runs").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "config.yaml").write_text(
        """
vision:
  depth:
    model_path: models/depth/missing_midas.pt
""".strip(),
        encoding="utf-8",
    )
    notifications = []
    opened_dirs = []
    class _FakeClipboard:
        def __init__(self):
            self._text = ""

        def setText(self, text):
            self._text = text

        def text(self):
            return self._text

    fake_clipboard = _FakeClipboard()
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    monkeypatch.setattr(
        health_page_module.QApplication,
        "clipboard",
        staticmethod(lambda: fake_clipboard),
    )
    monkeypatch.setattr(
        health_page_module.QDesktopServices,
        "openUrl",
        lambda url: opened_dirs.append(url.toLocalFile()) or True,
    )

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)

    expected_missing_path = str(tmp_path / "models" / "depth" / "missing_midas.pt")
    page._on_copy_config_path()
    assert fake_clipboard.text() == expected_missing_path
    assert notifications[-1] == ("已复制缺失路径: 深度模型", "OK")

    page._on_open_config_path_dir()
    assert notifications[-1] == ("目标目录不存在，请先创建目标目录", "WARN")
    assert opened_dirs == []

    page._on_create_config_path_dir()
    assert (tmp_path / "models" / "depth").is_dir()
    assert notifications[-1][1] == "OK"

    page._on_open_config_path_dir()
    assert [Path(path) for path in opened_dirs] == [tmp_path / "models" / "depth"]
    assert notifications[-1][1] == "OK"


def test_project_health_page_registered_in_navigation_and_layout(qtbot):
    nav = NavBar()
    qtbot.addWidget(nav)

    assert "project_health" in nav._buttons
    assert nav._buttons["project_health"].toolTip() == "项目健康"

    container = health_page_module.QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)

    assert "project_health" in manager._lazy_registry
    page = manager.project_health_page
    assert page is not None
    assert page.__class__.__name__ == "ProjectHealthPage"


def test_project_health_page_archives_historical_training_models(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(
        health_page_module,
        "collect_project_health",
        lambda project_root=None: _stub_results(),
    )
    notifications = []
    updates = []
    monkeypatch.setattr(
        health_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    def fake_archive(project_root=None):
        assert project_root == tmp_path
        return HistoricalTrainingArchiveResult(
            discovered_runs=2,
            archived_runs=2,
            archived_rel_paths=[
                "yolov8/weights/shape4_best.pt",
                "yolov8/weights/shape2_best.pt",
            ],
            primary_rel_paths=[
                "yolov8/weights/shape4_best.pt",
                "yolov8/weights/shape2_best.pt",
            ],
        )

    monkeypatch.setattr(health_page_module, "archive_historical_training_models", fake_archive)

    page = health_page_module.ProjectHealthPage(project_root=tmp_path)
    qtbot.addWidget(page)
    page.model_assets_updated.connect(updates.append)

    page._on_archive_training_models()
    qtbot.waitUntil(
        lambda: page._archive_models_thread is None and bool(notifications),
        timeout=5000,
    )

    assert "已归档 2 个模型文件" in page._status_lbl.text()
    assert notifications[-1] == ("历史模型归档完成：2 个文件已进入统一模型目录。", "OK")
    assert updates == [[
        "yolov8/weights/shape4_best.pt",
        "yolov8/weights/shape2_best.pt",
    ]]
    assert page._archive_models_btn.text() == "归档历史模型"
