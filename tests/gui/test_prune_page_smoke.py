from pathlib import Path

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
            {"prune": {"type": "structured", "ratio": 0.05, "ratio_step": 0.01}}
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
    assert page._ratio_spin.value() == 0.05
    assert page._ratio_spin.singleStep() == 0.01
    assert page._btn_run.text() == "开始剪枝"


def test_prune_page_result_populates_metrics(qtbot, monkeypatch):
    page = prune_page_module.PrunePage()
    qtbot.addWidget(page)
    output = Path("tests/pytest_tmp/prune_page/model-pruned.pt")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"artifact")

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
            "parameter_reduction_ratio": 0.31,
            "macs_reduction_ratio": 0.28,
            "baseline_map50": 0.88,
            "pruned_map50": 0.84,
            "map50_retention": 0.9545,
            "verified": True,
            "quality_verified": True,
            "pruned_model_path": str(output),
        }
    )

    assert page._metrics["original_size_mb"].text() == "12.34"
    assert page._metrics["pruned_size_mb"].text() == "7.89"
    assert page._metrics["compression_ratio"].text() == "36.0"
    assert page._metrics["parameter_reduction_ratio"].text() == "31.0"
    assert page._metrics["macs_reduction_ratio"].text() == "28.0"
    assert page._metrics["baseline_map50"].text() == "0.8800"
    assert page._metrics["pruned_map50"].text() == "0.8400"
    assert page._metrics["map50_retention"].text() == "95.5"
    assert page._btn_open.isEnabled() is True
    assert page._status_lbl.objectName() == "StatusSuccessLabel"
    assert "质量门禁" in page._status_lbl.text()
    assert notifications[-1][1] == "OK"


def test_prune_page_open_dir_without_result_reports_warning(qtbot, monkeypatch):
    page = prune_page_module.PrunePage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        prune_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page._out_path = ""
    page._on_open_dir()

    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert "暂无可打开的剪枝结果" in page._status_lbl.text()
    assert notifications[-1][1] == "WARN"


def test_prune_page_open_dir_failure_reports_error(qtbot, monkeypatch, tmp_path):
    page = prune_page_module.PrunePage()
    qtbot.addWidget(page)

    out_file = tmp_path / "model-pruned.pt"
    out_file.write_bytes(b"artifact")
    page._out_path = str(out_file)

    notifications = []
    monkeypatch.setattr(
        prune_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    def _raise_open_error(*_args, **_kwargs):
        raise OSError("file manager denied")

    monkeypatch.setattr(prune_page_module, "open_path", _raise_open_error)

    page._on_open_dir()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "打开剪枝结果目录失败" in page._status_lbl.text()
    assert "file manager denied" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"
