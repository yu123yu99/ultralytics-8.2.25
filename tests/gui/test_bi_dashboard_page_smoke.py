from yolov8.gui.widgets import bi_dashboard_page as bi_dashboard_page_module
from yolov8.gui.widgets import bi_dashboard_page_helpers as bi_helpers_module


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
