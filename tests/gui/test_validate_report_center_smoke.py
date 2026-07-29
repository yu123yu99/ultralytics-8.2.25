from pathlib import Path
from types import SimpleNamespace

from yolov8.gui.widgets import validate_page as validate_page_module


class _DummyConfig:
    def get(self, key: str, default=None):
        if key == "paths.data_config":
            return ""
        return default

    def get_model_path(self, default: str = "yolov8/weights/yolov8n.pt") -> str:
        return default


def _report_record(tmp_path, **kwargs):
    json_path = tmp_path / kwargs.get("json_name", "validation.json")
    json_path.write_text("{}", encoding="utf-8")
    return SimpleNamespace(
        generated_at=kwargs.get("generated_at", "2026-04-20 10:00:00"),
        model_path=kwargs.get("model_path", "yolov8/weights/factory_best.pt"),
        dataset_path=kwargs.get("dataset_path", "data/factory.yaml"),
        markdown_path=kwargs.get("markdown_path", ""),
        html_path=kwargs.get("html_path", ""),
        pdf_path=kwargs.get("pdf_path", ""),
        json_path=kwargs.get("json_path", str(json_path)),
        title=kwargs.get("title", "模型验证报告"),
        metrics=kwargs.get("metrics", {"mAP50": 0.91}),
    )


def _install_validate_report_dependencies(monkeypatch, tmp_path, *, reports=None, digest_path=None, open_url=True):
    reports = list(reports) if reports is not None else [_report_record(tmp_path)]
    digest_path = digest_path or (tmp_path / "validation_digest.md")
    digest_path.write_text("# 验证报告中心筛选摘要\n", encoding="utf-8")
    opened_urls = []
    notifications = []

    monkeypatch.setattr(validate_page_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(validate_page_module, "find_preferred_trained_model", lambda _cfg: "")
    monkeypatch.setattr(validate_page_module, "list_validation_report_records", lambda limit=80: list(reports))
    monkeypatch.setattr(
        validate_page_module,
        "build_validation_report_preview",
        lambda record: f"模型：{record.model_path}",
    )
    monkeypatch.setattr(validate_page_module, "export_validation_report_digest", lambda records: digest_path)
    monkeypatch.setattr(validate_page_module, "resolve_validation_report_dir", lambda: tmp_path / "validation_reports")
    monkeypatch.setattr(
        validate_page_module.QDesktopServices,
        "openUrl",
        staticmethod(lambda url: opened_urls.append(url.toLocalFile()) or bool(open_url)),
    )
    monkeypatch.setattr(
        validate_page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )
    return opened_urls, notifications


def test_validate_page_report_center_lists_and_opens_reports(qtbot, monkeypatch, tmp_path):
    markdown_path = tmp_path / "validation_20260420_100000_factory_best.md"
    html_path = tmp_path / "validation_20260420_100000_factory_best.html"
    pdf_path = tmp_path / "validation_20260420_100000_factory_best.pdf"
    json_path = tmp_path / "validation_20260420_100000_factory_best.json"
    markdown_path.write_text("# 模型验证报告\n", encoding="utf-8")
    html_path.write_text("<html></html>", encoding="utf-8")
    pdf_path.write_bytes(b"%PDF-1.4\n")
    json_path.write_text("{}", encoding="utf-8")

    notifications = []
    opened_urls = []
    report = SimpleNamespace(
        generated_at="2026-04-20 10:00:00",
        model_path="yolov8/weights/factory_best.pt",
        dataset_path="data/factory.yaml",
        markdown_path=str(markdown_path),
        html_path=str(html_path),
        pdf_path=str(pdf_path),
        json_path=str(json_path),
        title="模型验证报告",
        metrics={"mAP50": 0.91},
    )

    monkeypatch.setattr(validate_page_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(validate_page_module, "find_preferred_trained_model", lambda _cfg: "")
    monkeypatch.setattr(
        validate_page_module,
        "list_validation_report_records",
        lambda limit=80: [report],
    )
    monkeypatch.setattr(
        validate_page_module,
        "build_validation_report_preview",
        lambda record: f"模型：{record.model_path}\nmAP50：0.9100",
    )
    monkeypatch.setattr(
        validate_page_module.QDesktopServices,
        "openUrl",
        staticmethod(lambda url: opened_urls.append(url.toLocalFile()) or True),
    )
    monkeypatch.setattr(
        validate_page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)

    page._on_open_report_center()

    assert page._report_center_dialog.isVisible()
    assert page._report_list.count() == 1
    assert "factory_best.pt" in page._report_list.item(0).text()
    assert "mAP50" in page._report_preview.toPlainText()

    page._open_selected_report("html_path", "HTML")

    assert Path(opened_urls[-1]) == html_path
    assert notifications[-1] == ("已打开验证报告HTML文件", "OK")


def test_validate_page_report_center_can_filter_and_export_digest(qtbot, monkeypatch, tmp_path):
    factory_json = tmp_path / "factory.json"
    line_json = tmp_path / "line.json"
    digest_path = tmp_path / "validation_digest.md"
    factory_json.write_text("{}", encoding="utf-8")
    line_json.write_text("{}", encoding="utf-8")
    digest_path.write_text("# 验证报告中心筛选摘要\n", encoding="utf-8")

    notifications = []
    opened_urls = []
    exported = []
    reports = [
        SimpleNamespace(
            generated_at="2026-04-20 10:00:00",
            model_path="yolov8/weights/factory_best.pt",
            dataset_path="data/factory.yaml",
            markdown_path="",
            html_path="",
            pdf_path="",
            json_path=str(factory_json),
            title="模型验证报告",
            metrics={"mAP50": 0.91},
        ),
        SimpleNamespace(
            generated_at="2026-04-20 11:00:00",
            model_path="yolov8/weights/line_best.pt",
            dataset_path="data/line.yaml",
            markdown_path="",
            html_path="",
            pdf_path="",
            json_path=str(line_json),
            title="模型验证报告",
            metrics={"mAP50": 0.82},
        ),
    ]

    monkeypatch.setattr(validate_page_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(validate_page_module, "find_preferred_trained_model", lambda _cfg: "")
    monkeypatch.setattr(validate_page_module, "list_validation_report_records", lambda limit=80: reports)
    monkeypatch.setattr(
        validate_page_module,
        "build_validation_report_preview",
        lambda record: f"模型：{record.model_path}",
    )
    monkeypatch.setattr(
        validate_page_module,
        "export_validation_report_digest",
        lambda records: exported.append([item.model_path for item in records]) or digest_path,
    )
    monkeypatch.setattr(
        validate_page_module.QDesktopServices,
        "openUrl",
        staticmethod(lambda url: opened_urls.append(url.toLocalFile()) or True),
    )
    monkeypatch.setattr(
        validate_page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    page._on_open_report_center()

    page._report_filter_edit.setText("factory")

    assert page._report_list.count() == 1
    assert "factory_best.pt" in page._report_list.item(0).text()
    assert "1" in page._report_count_lbl.text()
    assert "2" in page._report_count_lbl.text()

    page._export_filtered_report_digest()

    assert exported == [["yolov8/weights/factory_best.pt"]]
    assert Path(opened_urls[-1]) == digest_path
    assert notifications[-1][1] == "OK"


def test_validate_page_report_center_refresh_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _opened_urls, notifications = _install_validate_report_dependencies(monkeypatch, tmp_path)
    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    page._on_open_report_center()
    assert page._report_list.count() == 1

    def _raise_refresh_error(limit=80):
        raise RuntimeError("validation report index locked")

    monkeypatch.setattr(validate_page_module, "list_validation_report_records", _raise_refresh_error)

    page._refresh_report_center(show_toast=True)

    assert page._report_status_lbl.objectName() == "StatusErrorLabel"
    assert "刷新验证报告中心失败" in page._report_status_lbl.text()
    assert "validation report index locked" in page._report_status_lbl.text()
    assert page._report_list.count() == 0
    assert "validation report index locked" in page._report_preview.toPlainText()
    assert notifications[-1][1] == "ERROR"


def test_validate_page_report_center_export_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _opened_urls, notifications = _install_validate_report_dependencies(monkeypatch, tmp_path)
    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    page._on_open_report_center()

    def _raise_export_error(records):
        raise RuntimeError("digest writer locked")

    monkeypatch.setattr(validate_page_module, "export_validation_report_digest", _raise_export_error)

    page._export_filtered_report_digest()

    assert page._report_status_lbl.objectName() == "StatusErrorLabel"
    assert "导出验证报告筛选摘要失败" in page._report_status_lbl.text()
    assert "digest writer locked" in page._report_status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_validate_page_report_center_open_missing_report_reports_error(qtbot, monkeypatch, tmp_path):
    report = _report_record(tmp_path, html_path=str(tmp_path / "missing.html"))
    _opened_urls, notifications = _install_validate_report_dependencies(monkeypatch, tmp_path, reports=[report])
    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    page._on_open_report_center()

    page._open_selected_report("html_path", "HTML")

    assert page._report_status_lbl.objectName() == "StatusErrorLabel"
    assert "HTML 文件暂未生成" in page._report_status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_validate_page_report_center_without_selection_reports_warning(qtbot, monkeypatch, tmp_path):
    _opened_urls, notifications = _install_validate_report_dependencies(monkeypatch, tmp_path, reports=[])
    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    page._on_open_report_center()

    page._open_selected_report("html_path", "HTML")

    assert page._report_status_lbl.objectName() == "StatusWarningLabel"
    assert "请先选择一条验证报告记录" in page._report_status_lbl.text()
    assert notifications[-1][1] == "WARN"


def test_validate_page_report_center_empty_filter_reports_warning(qtbot, monkeypatch, tmp_path):
    _opened_urls, notifications = _install_validate_report_dependencies(monkeypatch, tmp_path)
    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    page._on_open_report_center()

    page._report_filter_edit.setText("no-such-model")

    assert page._report_status_lbl.objectName() == "StatusWarningLabel"
    assert "当前筛选条件下没有匹配的验证报告" in page._report_status_lbl.text()
    assert page._report_export_digest_btn.isEnabled() is False

    page._export_filtered_report_digest()

    assert "当前筛选结果为空" in page._report_status_lbl.text()
    assert notifications[-1][1] == "WARN"


def test_validate_page_report_center_open_directory_failure_reports_error(qtbot, monkeypatch, tmp_path):
    _opened_urls, notifications = _install_validate_report_dependencies(monkeypatch, tmp_path, open_url=False)
    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    page._on_open_report_center()

    page._open_report_directory()

    assert page._report_status_lbl.objectName() == "StatusErrorLabel"
    assert "打开验证报告目录失败" in page._report_status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_validate_page_report_center_preview_failure_isolated_from_qt_slot(qtbot, monkeypatch, tmp_path):
    _opened_urls, notifications = _install_validate_report_dependencies(monkeypatch, tmp_path)

    def _raise_preview_error(_record):
        raise UnicodeError("report markdown encoding is invalid")

    monkeypatch.setattr(validate_page_module, "build_validation_report_preview", _raise_preview_error)
    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)

    page._on_open_report_center()

    assert page._report_center_dialog.isVisible()
    assert page._report_status_lbl.objectName() == "StatusErrorLabel"
    assert "加载验证报告预览失败" in page._report_status_lbl.text()
    assert "report markdown encoding is invalid" in page._report_preview.toPlainText()
    assert page._report_open_md_btn.isEnabled() is False
    assert page._report_open_html_btn.isEnabled() is False
    assert page._report_open_pdf_btn.isEnabled() is False
    assert notifications[-1][1] == "ERROR"


def test_validate_page_report_center_open_file_exception_reports_error(qtbot, monkeypatch, tmp_path):
    html_path = tmp_path / "validation.html"
    html_path.write_text("<html></html>", encoding="utf-8")
    report = _report_record(tmp_path, html_path=str(html_path))
    _opened_urls, notifications = _install_validate_report_dependencies(
        monkeypatch,
        tmp_path,
        reports=[report],
    )
    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    page._on_open_report_center()

    def _raise_open_error(_url):
        raise OSError("desktop opener unavailable")

    monkeypatch.setattr(validate_page_module.QDesktopServices, "openUrl", staticmethod(_raise_open_error))

    page._open_selected_report("html_path", "HTML")

    assert page._report_status_lbl.objectName() == "StatusErrorLabel"
    assert "打开验证报告HTML文件失败" in page._report_status_lbl.text()
    assert "desktop opener unavailable" in page._report_status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_validate_page_report_center_export_open_exception_reports_error(qtbot, monkeypatch, tmp_path):
    _opened_urls, notifications = _install_validate_report_dependencies(monkeypatch, tmp_path)
    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    page._on_open_report_center()

    def _raise_open_error(_url):
        raise OSError("digest opener unavailable")

    monkeypatch.setattr(validate_page_module.QDesktopServices, "openUrl", staticmethod(_raise_open_error))

    page._export_filtered_report_digest()

    assert page._report_status_lbl.objectName() == "StatusErrorLabel"
    assert "导出验证报告筛选摘要失败" in page._report_status_lbl.text()
    assert "digest opener unavailable" in page._report_status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_validate_page_report_center_directory_creation_exception_reports_error(qtbot, monkeypatch, tmp_path):
    occupied_path = tmp_path / "occupied"
    occupied_path.write_text("not a directory", encoding="utf-8")
    _opened_urls, notifications = _install_validate_report_dependencies(monkeypatch, tmp_path)
    monkeypatch.setattr(validate_page_module, "resolve_validation_report_dir", lambda: occupied_path)
    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    page._on_open_report_center()

    page._open_report_directory()

    assert page._report_status_lbl.objectName() == "StatusErrorLabel"
    assert "打开验证报告目录失败" in page._report_status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_validate_page_report_center_dialog_creation_exception_isolated(qtbot, monkeypatch, tmp_path):
    _opened_urls, notifications = _install_validate_report_dependencies(monkeypatch, tmp_path)
    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)

    def _raise_dialog_error():
        raise RuntimeError("dialog construction failed")

    monkeypatch.setattr(page, "_create_report_center_dialog", _raise_dialog_error)

    page._on_open_report_center()

    assert page._report_center_dialog is None
    assert "dialog construction failed" in notifications[-1][0]
    assert notifications[-1][1] == "ERROR"
