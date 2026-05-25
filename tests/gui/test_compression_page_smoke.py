from yolov8.gui.widgets import gui_defaults as gui_defaults_module
from yolov8.gui.widgets import compression_page as compression_page_module


class _DummyConfig:
    def __init__(self, data: dict | None = None):
        self._data = data or {}

    def get(self, key: str, default=None):
        value = self._data
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value

    def get_model_path(self, default: str = "yolov8/weights/yolov8n.pt") -> str:
        return default


def test_compression_page_uses_extracted_helpers_and_sections(qtbot, monkeypatch):
    monkeypatch.setattr(compression_page_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(
        gui_defaults_module,
        "get_config_manager",
        lambda: _DummyConfig(
            {
                "gui": {
                    "defaults": {
                        "compression": {
                            "quantization_enabled": False,
                            "pruning_enabled": False,
                            "quant_type": "fp16",
                            "prune_ratio": 0.35,
                            "prune_step": 0.07,
                            "min_accuracy": 0.12,
                            "min_accuracy_step": 0.03,
                        },
                    },
                },
            }
        ),
    )

    page = compression_page_module.CompressionPage()
    qtbot.addWidget(page)

    assert page is not None
    assert compression_page_module._CompressionThread.__module__.endswith(
        "compression_page_helpers"
    )
    assert page._build_ui.__module__.endswith("compression_page_sections")
    assert page._build_controls_panel.__module__.endswith(
        "compression_page_sections"
    )
    assert page._build_results_panel.__module__.endswith(
        "compression_page_sections"
    )
    assert page._chk_quant.isChecked() is False
    assert page._chk_prune.isChecked() is False
    assert page._quant_combo.currentData() == "fp16"
    assert page._prune_spin.value() == 0.35
    assert page._prune_spin.singleStep() == 0.07
    assert page._min_acc_spin.value() == 0.12
    assert page._min_acc_spin.singleStep() == 0.03
    assert page._btn_run.text() == "开始压缩"


def test_compression_page_done_populates_table(qtbot, monkeypatch):
    page = compression_page_module.CompressionPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        compression_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page._on_done(
        {
            "stages": [
                {
                    "stage": 1,
                    "method": "quantization",
                    "compression_ratio": 0.4,
                    "accuracy_drop": 0.0123,
                },
                {
                    "stage": 2,
                    "method": "pruning",
                    "compression_ratio": 0.55,
                    "accuracy_drop": 0.021,
                },
            ],
            "total_compression_ratio": 0.67,
        }
    )

    assert page._table.rowCount() == 2
    assert page._table.item(0, 1).text() == "量化"
    assert page._table.item(1, 2).text() == "55.0%"
    assert notifications[-1][1] == "OK"
