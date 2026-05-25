from pathlib import Path
from types import SimpleNamespace

from yolov8.gui.widgets import validate_page as validate_page_module


def test_validate_page_report_center_lists_and_opens_reports(qtbot, monkeypatch, tmp_path):
    class _DummyConfig:
        def get(self, key: str, default=None):
            if key == "paths.data_config":
                return ""
            return default

        def get_model_path(self, default: str = "yolov8/weights/yolov8n.pt") -> str:
            return default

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
    class _DummyConfig:
        def get(self, key: str, default=None):
            if key == "paths.data_config":
                return ""
            return default

        def get_model_path(self, default: str = "yolov8/weights/yolov8n.pt") -> str:
            return default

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
