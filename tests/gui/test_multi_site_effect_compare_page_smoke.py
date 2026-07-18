from types import SimpleNamespace

from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets import multi_site_effect_compare_page as page_module
from yolov8.gui.widgets.nav_bar import NavBar


def _report(**kwargs):
    return SimpleNamespace(
        report_id=kwargs.get("report_id", "effect_001"),
        generated_at=kwargs.get("generated_at", "2026-04-22 10:00:00"),
        model_path=kwargs.get("model_path", "weights/release.pt"),
        dataset_name=kwargs.get("dataset_name", "施工数据集"),
        before_fps=kwargs.get("before_fps", 18.0),
        after_fps=kwargs.get("after_fps", 22.0),
        improved_sites=kwargs.get("improved_sites", 1),
        regressed_sites=kwargs.get("regressed_sites", 0),
        verdict=kwargs.get("verdict", "多站点效果整体改善"),
        markdown_path=kwargs.get("markdown_path", "effect.md"),
        html_path=kwargs.get("html_path", "effect.html"),
        pdf_path=kwargs.get("pdf_path", "effect.pdf"),
        suggestions=kwargs.get("suggestions", ["建议继续观察。"]),
        rows=[
            {
                "site_id": "site_a",
                "site_name": "一号站点",
                "group_name": "华东",
                "before_risk": 68.0,
                "after_risk": 42.0,
                "risk_delta": -26.0,
                "before_alerts": 5,
                "after_alerts": 2,
                "alert_delta": -3,
                "verdict": "改善",
            }
        ],
        camera_rows=[
            {
                "camera_id": "cam_a",
                "camera_label": "A门",
                "policy_model": "weights/release.pt",
                "before_alerts": 3,
                "after_alerts": 1,
                "alert_delta": -2,
                "confidence": 0.45,
                "enabled": True,
                "impact": "告警下降",
            }
        ],
        class_deltas=[{"category": "安全帽", "before_alerts": 3, "after_alerts": 1, "alert_delta": -2}],
        model_diffs=[{"label": "当前发布模型", "model_path": "weights/release.pt", "dataset_name": "施工数据集", "fps_delta": 4.0, "alert_delta": -3}],
        roi_rule_rows=[{"camera_id": "cam_a", "camera_label": "A门", "roi": "0,0,100,100", "alert_rule": "安全帽", "confidence": 0.45, "model_path": "weights/release.pt", "impact": "当前策略稳定"}],
    )


def test_multi_site_effect_compare_page_renders_and_applies_context(qtbot, monkeypatch, tmp_path):
    report = _report()
    monkeypatch.setattr(page_module, "list_multi_site_effect_comparison_reports", lambda **kwargs: [report])
    monkeypatch.setattr(page_module, "build_multi_site_effect_comparison_report", lambda **kwargs: report)
    monkeypatch.setattr(page_module.ToastNotification, "show_message", staticmethod(lambda *args, **kwargs: None))

    page = page_module.MultiSiteEffectComparePage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._table.rowCount() == 1
    assert page._camera_table.rowCount() == 1
    assert page._class_table.rowCount() == 1
    assert page._model_table.rowCount() == 1
    assert page._roi_rule_table.rowCount() == 1
    assert "整体改善" in page._summary_lbl.text()

    page.apply_navigation_context({"site_id": "site_a"})
    assert "一号站点" in page._detail_text.toPlainText()

    page.apply_navigation_context({"camera_id": "cam_a"})
    assert "A门" in page._detail_text.toPlainText()


def test_multi_site_effect_compare_page_support_matrix_visible(qtbot, monkeypatch, tmp_path):
    report = _report()
    monkeypatch.setattr(page_module, "list_multi_site_effect_comparison_reports", lambda **kwargs: [report])

    page = page_module.MultiSiteEffectComparePage(project_root=tmp_path)
    qtbot.addWidget(page)

    assert page._support_table.rowCount() > 0
    assert page._support_summary_lbl.text()
    assert page._support_table.item(0, 0).text()


def test_multi_site_effect_compare_page_registered_in_navigation_and_layout(qtbot):
    nav = NavBar()
    qtbot.addWidget(nav)
    assert "multi_site_ops_center" in nav._buttons
    assert "multi_site_effect_compare" not in nav._buttons

    container = QWidget()
    qtbot.addWidget(container)
    manager = LayoutManager(container)
    assert "multi_site_effect_compare" not in manager._lazy_registry
    assert "multi_site_ops_center" in manager._lazy_registry
    assert manager._resolve_page_alias("multi_site_effect_compare") == (
        "multi_site_ops_center",
        {"multi_site_tab": "multi_site_effect_compare"},
    )


def test_multi_site_effect_compare_page_refresh_failure_reports_error(qtbot, monkeypatch, tmp_path):
    report = _report()
    notifications = []
    monkeypatch.setattr(page_module, "list_multi_site_effect_comparison_reports", lambda **kwargs: [report])
    monkeypatch.setattr(page_module, "build_multi_site_effect_comparison_report", lambda **kwargs: report)
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.MultiSiteEffectComparePage(project_root=tmp_path)
    qtbot.addWidget(page)
    assert page._table.rowCount() == 1

    def _raise_refresh_error(**_kwargs):
        raise RuntimeError("effect index locked")

    monkeypatch.setattr(page_module, "list_multi_site_effect_comparison_reports", _raise_refresh_error)

    page._refresh_page()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "刷新多站点效果对比失败" in page._status_lbl.text()
    assert "effect index locked" in page._status_lbl.text()
    assert page._table.rowCount() == 0
    assert page._camera_table.rowCount() == 0
    assert page._class_table.rowCount() == 0
    assert notifications[-1][1] == "ERROR"


def test_multi_site_effect_compare_page_generate_failure_reports_error(qtbot, monkeypatch, tmp_path):
    report = _report()
    notifications = []
    monkeypatch.setattr(page_module, "list_multi_site_effect_comparison_reports", lambda **kwargs: [report])
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.MultiSiteEffectComparePage(project_root=tmp_path)
    qtbot.addWidget(page)

    def _raise_generate_error(**_kwargs):
        raise RuntimeError("comparison worker failed")

    monkeypatch.setattr(page_module, "build_multi_site_effect_comparison_report", _raise_generate_error)

    page._generate_report()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "生成多站点效果对比失败" in page._status_lbl.text()
    assert "comparison worker failed" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_multi_site_effect_compare_page_open_failure_reports_status(qtbot, monkeypatch, tmp_path):
    notifications = []
    monkeypatch.setattr(page_module, "list_multi_site_effect_comparison_reports", lambda **kwargs: [])
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.MultiSiteEffectComparePage(project_root=tmp_path)
    qtbot.addWidget(page)

    page._open_report()

    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert "请先生成一份效果对比报告" in page._status_lbl.text()
    assert notifications[-1][1] == "WARN"


def test_multi_site_effect_compare_page_navigation_miss_reports_status(qtbot, monkeypatch, tmp_path):
    report = _report()
    notifications = []
    monkeypatch.setattr(page_module, "list_multi_site_effect_comparison_reports", lambda **kwargs: [report])
    monkeypatch.setattr(page_module, "build_multi_site_effect_comparison_report", lambda **kwargs: report)
    monkeypatch.setattr(
        page_module.ToastNotification,
        "show_message",
        staticmethod(lambda message, level="INFO", **_kwargs: notifications.append((message, level))),
    )

    page = page_module.MultiSiteEffectComparePage(project_root=tmp_path)
    qtbot.addWidget(page)

    page.apply_navigation_context({"site_id": "site_missing", "camera_id": "cam_missing"})

    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert "未找到深链上下文对应的站点或摄像头" in page._status_lbl.text()
    assert notifications[-1][1] == "WARN"
