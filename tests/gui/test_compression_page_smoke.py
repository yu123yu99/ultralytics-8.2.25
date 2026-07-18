import logging

from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QHeaderView

from yolov8.gui.widgets import gui_defaults as gui_defaults_module
from yolov8.gui.widgets import compression_page as compression_page_module
from yolov8.gui.widgets import compression_page_helpers as helpers_module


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
                            "prune_ratio": 0.02,
                            "prune_step": 0.01,
                            "min_accuracy": 0.12,
                            "min_accuracy_step": 0.03,
                            "model_dialog_initial_dir": ".",
                            "output_dialog_initial_dir": ".",
                            "dataset_dialog_initial_dir": ".",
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
    assert page._quant_combo.isEnabled() is False
    assert page._prune_spin.minimum() == 0.01
    assert page._prune_spin.maximum() == 0.1
    assert page._prune_spin.value() == 0.02
    assert page._prune_spin.singleStep() == 0.01
    assert page._prune_spin.isEnabled() is False
    assert page._min_acc_spin.value() == 0.12
    assert page._min_acc_spin.singleStep() == 0.03
    assert page._btn_run.text() == "开始压缩"


def test_compression_page_result_columns_fit_content(qtbot):
    page = compression_page_module.CompressionPage()
    qtbot.addWidget(page)
    header = page._table.horizontalHeader()
    results_panel = page._table.parentWidget()

    assert results_panel.layout().contentsMargins().left() == 8
    assert (
        header.sectionResizeMode(0)
        == QHeaderView.ResizeMode.ResizeToContents
    )
    assert header.sectionResizeMode(1) == QHeaderView.ResizeMode.Stretch
    assert (
        header.sectionResizeMode(2)
        == QHeaderView.ResizeMode.ResizeToContents
    )
    assert (
        header.sectionResizeMode(3)
        == QHeaderView.ResizeMode.ResizeToContents
    )
    assert page._table.verticalHeader().isVisible() is False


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
            "success": True,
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


def test_compression_page_reports_failed_and_cancelled_results(qtbot, monkeypatch):
    page = compression_page_module.CompressionPage()
    qtbot.addWidget(page)
    notifications = []
    monkeypatch.setattr(
        compression_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page._on_done({"success": False, "errors": ["artifact missing"], "stages": []})
    assert notifications[-1][1] == "ERROR"
    assert "artifact missing" in page._log_edit.toPlainText()

    page._on_done({"success": False, "cancelled": True, "stages": []})
    assert notifications[-1][1] == "WARN"


def test_compression_page_orders_pruning_before_export_quantization(qtbot):
    page = compression_page_module.CompressionPage()
    qtbot.addWidget(page)
    page._chk_prune.setChecked(True)
    page._chk_quant.setChecked(True)

    assert page._collect_methods() == ["pruning", "quantization"]
    assert page._prune_spin.isEnabled() is True
    assert page._quant_combo.isEnabled() is True


def test_compression_page_requires_validation_dataset(
    qtbot,
    monkeypatch,
) -> None:
    page = compression_page_module.CompressionPage()
    qtbot.addWidget(page)
    page._model_path = "model.pt"
    page._chk_prune.setChecked(True)
    notifications = []
    monkeypatch.setattr(
        compression_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page._on_run()

    assert page._thread is None
    assert notifications[-1][1] == "WARN"
    assert "数据集 YAML" in notifications[-1][0]


def test_compression_thread_releases_log_handlers_and_forwards_cancellation(
    monkeypatch,
    tmp_path,
):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    data_config = tmp_path / "data.yaml"
    data_config.write_text("path: .\n", encoding="utf-8")
    calls = []

    class Pipeline:
        def __init__(self, model_path, config):
            calls.append((model_path, config.methods))

        def run_pipeline(self, **kwargs):
            calls.append(kwargs)
            return {"success": False, "errors": ["stage failed"], "stages": []}

    monkeypatch.setattr(
        "yolov8.optimization.compression_pipeline.CompressionPipeline",
        Pipeline,
    )
    logger_names = (
        "yolov8.optimization.compression_pipeline",
        "yolov8.optimization.optimizer",
    )
    before = {
        name: (list(logging.getLogger(name).handlers), logging.getLogger(name).level)
        for name in logger_names
    }
    thread = helpers_module._CompressionThread(
        model_path=str(model_path),
        output_dir=str(tmp_path / "output"),
        methods=["pruning"],
        quant_type="int8",
        prune_ratio=0.02,
        min_accuracy=0.0,
        data_config=str(data_config),
    )
    results = []
    thread.finished_ok.connect(results.append)

    thread.run()

    assert results[0]["success"] is False
    assert callable(calls[1]["should_stop"])
    assert calls[1]["data_config"] == str(data_config)
    for name in logger_names:
        logger = logging.getLogger(name)
        assert logger.handlers == before[name][0]
        assert logger.level == before[name][1]


def test_compression_page_close_waits_for_running_stage(qtbot):
    page = compression_page_module.CompressionPage()
    qtbot.addWidget(page)

    class BusyThread:
        def __init__(self):
            self.interrupted = False
            self.finished = False

        def isRunning(self):
            return True

        def requestInterruption(self):
            self.interrupted = True

        def wait(self, timeout):
            assert timeout == page._shutdown_timeout_ms
            return self.finished

    thread = BusyThread()
    page._thread = thread
    blocked_event = QCloseEvent()
    page.closeEvent(blocked_event)
    assert thread.interrupted is True
    assert blocked_event.isAccepted() is False

    thread.finished = True
    accepted_event = QCloseEvent()
    page.closeEvent(accepted_event)
    assert accepted_event.isAccepted() is True
