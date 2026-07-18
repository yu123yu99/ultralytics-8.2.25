from PySide6.QtGui import QColor
from PySide6.QtWidgets import QLabel

from yolov8.gui.utils.qss_loader import load_stylesheet
from yolov8.gui.widgets import bi_dashboard_page as bi_dashboard_page_module
from yolov8.gui.widgets import bi_dashboard_page_helpers as bi_helpers_module


def _dark_pixel_ratio(widget, *, threshold: float = 120.0) -> float:
    image = widget.grab().toImage()
    total = image.width() * image.height()
    dark_pixels = 0
    for y in range(image.height()):
        for x in range(image.width()):
            color = QColor(image.pixel(x, y))
            luminance = color.red() * 0.2126 + color.green() * 0.7152 + color.blue() * 0.0722
            dark_pixels += luminance < threshold
    return dark_pixels / max(total, 1)


def test_bi_dashboard_page_uses_extracted_helpers_and_sections(qtbot, monkeypatch):
    monkeypatch.setattr(
        bi_dashboard_page_module.QTimer,
        "singleShot",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        bi_dashboard_page_module.BIDashboardPage,
        "_refresh",
        lambda self: None,
    )

    page = bi_dashboard_page_module.BIDashboardPage()
    qtbot.addWidget(page)

    assert page is not None
    assert bi_helpers_module._LineChartWidget.__module__.endswith(
        "bi_dashboard_page_helpers"
    )
    assert bi_helpers_module._BarChartWidget.__module__.endswith(
        "bi_dashboard_page_helpers"
    )
    assert bi_helpers_module._HeatmapWidget.__module__.endswith(
        "bi_dashboard_page_helpers"
    )
    assert page._build_ui.__module__.endswith("bi_dashboard_page_sections")
    assert page._line_chart is not None
    assert page._bar_chart is not None
    assert page._heatmap is not None
    assert page.objectName() == "BIDashboardPage"
    assert page._line_chart.objectName() == "BILineChart"
    assert page._bar_chart.objectName() == "BIBarChart"
    assert page._heatmap.objectName() == "BIHeatmap"
    for label in page.findChildren(QLabel):
        assert label.styleSheet() == ""


def test_bi_dashboard_charts_follow_light_theme(qtbot, qapp, monkeypatch):
    monkeypatch.setattr(bi_dashboard_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(bi_dashboard_page_module.BIDashboardPage, "_refresh", lambda self: None)
    previous_style = qapp.styleSheet()
    page = None
    try:
        qapp.setStyleSheet(load_stylesheet("command_center_light"))
        page = bi_dashboard_page_module.BIDashboardPage()
        qtbot.addWidget(page)
        page.resize(1100, 760)
        page._line_chart.set_data({"person": [1.0, 3.0, 2.0]}, ["10:00", "10:01", "10:02"])
        page._bar_chart.set_data({"person": 5, "car": 3})
        page._heatmap.set_data(
            [{"bucket": "2026-07-05 10:00", "rule_id": "zone_alert", "count": 2}]
        )
        page.show()
        qapp.processEvents()

        assert page._line_chart.chartBackground.name().upper() == "#FFFFFF"
        for chart in (page._line_chart, page._bar_chart, page._heatmap):
            assert _dark_pixel_ratio(chart) < 0.08
    finally:
        if page is not None:
            page.close()
            qapp.processEvents()
        qapp.setStyleSheet(previous_style)


def test_bi_dashboard_page_feed_stats_records_counts(monkeypatch):
    recorded = {}

    class _FakeRecorder:
        def record_stats(self, cam_id, class_counts):
            recorded["cam_id"] = cam_id
            recorded["class_counts"] = class_counts

    class _FakeBIStatsRecorder:
        @staticmethod
        def instance():
            return _FakeRecorder()

    import sys
    import types

    fake_module = types.ModuleType("yolov8.core.bi_stats_recorder")
    fake_module.BIStatsRecorder = _FakeBIStatsRecorder
    monkeypatch.setitem(sys.modules, "yolov8.core.bi_stats_recorder", fake_module)

    page = bi_dashboard_page_module.BIDashboardPage.__new__(bi_dashboard_page_module.BIDashboardPage)
    page.feed_stats({"class_counts": {"person": 3, "car": 1}}, cam_id=7)

    assert recorded["cam_id"] == 7
    assert recorded["class_counts"] == {"person": 3, "car": 1}
