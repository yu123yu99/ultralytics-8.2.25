from yolov8.gui.widgets import gui_defaults as gui_defaults_module
from yolov8.gui.widgets import prune_page as prune_page_module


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


def test_prune_page_uses_extracted_helpers_and_sections(qtbot, monkeypatch):
    monkeypatch.setattr(
        gui_defaults_module,
        "get_config_manager",
        lambda: _GuiDefaultConfig(
            {"prune": {"type": "structured", "ratio": 0.45, "ratio_step": 0.1}}
        ),
    )

    page = prune_page_module.PrunePage()
    qtbot.addWidget(page)

    assert page is not None
    assert prune_page_module._PruneThread.__module__.endswith(
        "prune_page_helpers"
    )
    assert page._build_ui.__module__.endswith("prune_page_sections")
    assert page._build_controls_panel.__module__.endswith("prune_page_sections")
    assert page._build_results_panel.__module__.endswith("prune_page_sections")
    assert page._type_combo.currentData() == "structured"
    assert page._ratio_spin.value() == 0.45
    assert page._ratio_spin.singleStep() == 0.1
    assert page._btn_run.text() == "开始剪枝"


def test_prune_page_result_populates_metrics(qtbot, monkeypatch):
    page = prune_page_module.PrunePage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        prune_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page._on_result(
        {
            "original_size_mb": 12.34,
            "pruned_size_mb": 7.89,
            "compression_ratio": 36.0,
            "pruned_model_path": "runs/prune/model-pruned.pt",
        }
    )

    assert page._metrics["original_size_mb"].text() == "12.34"
    assert page._metrics["pruned_size_mb"].text() == "7.89"
    assert page._metrics["compression_ratio"].text() == "36.0"
    assert page._btn_open.isEnabled() is True
    assert notifications[-1][1] == "OK"
