from types import SimpleNamespace

from yolov8.gui.widgets import gui_defaults as gui_defaults_module
from yolov8.gui.widgets import profiler_page as profiler_page_module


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


def test_profiler_page_uses_extracted_helpers_and_sections(qtbot, monkeypatch):
    monkeypatch.setattr(
        gui_defaults_module,
        "get_config_manager",
        lambda: _GuiDefaultConfig(
            {
                "profiler": {
                    "default_device": "cuda",
                    "default_imgsz": 1280,
                    "repeat_count": 23,
                },
            }
        ),
    )

    page = profiler_page_module.ProfilerPage()
    qtbot.addWidget(page)

    assert page is not None
    assert profiler_page_module.create_profiler_thread.__module__.endswith(
        "profiler_page_helpers"
    )
    assert page._build_ui.__module__.endswith("profiler_page_sections")
    assert page._build_config_card.__module__.endswith("profiler_page_sections")
    assert page._build_results_table.__module__.endswith("profiler_page_sections")
    assert page._dev_combo.currentData() == "cuda"
    assert page._imgsz_combo.currentText() == "1280"
    assert page._repeat_spin.value() == 23
    assert page._btn.text() == "开始分析"


def test_profiler_page_done_populates_summary_and_table(qtbot, monkeypatch):
    page = profiler_page_module.ProfilerPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        profiler_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    stats = [
        SimpleNamespace(
            name="layer_b",
            type_name="Conv",
            params=2048,
            latency_ms=2.5,
            output_shape="1x32x80x80",
        ),
        SimpleNamespace(
            name="layer_a",
            type_name="BN",
            params=128,
            latency_ms=0.8,
            output_shape="1x32x80x80",
        ),
    ]

    page._on_done(stats)

    assert page._table.rowCount() == 2
    assert "总层数: 2" == page._total_lbl.text()
    assert "layer_b" in page._top_layer.text()
    assert "2.500 ms" in page._top_layer.text()
    assert notifications[-1][1] == "OK"
