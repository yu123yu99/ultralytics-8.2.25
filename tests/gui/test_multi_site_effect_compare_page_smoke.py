from types import SimpleNamespace

from PySide6.QtWidgets import QWidget

from yolov8.gui.main_window.layout_manager import LayoutManager
from yolov8.gui.widgets import multi_site_effect_compare_page as page_module
from yolov8.gui.widgets.nav_bar import NavBar


def _report():
    return SimpleNamespace(
        report_id="effect_001",
        generated_at="2026-04-22 10:00:00",
        model_path="weights/release.pt",
        dataset_name="施工数据集",
        before_fps=18.0,
        after_fps=22.0,
        improved_sites=1,
        regressed_sites=0,
        verdict="多站点效果整体改善",
        markdown_path="effect.md",
        html_path="effect.html",
        pdf_path="effect.pdf",
        suggestions=["建议继续观察。"],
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
