from pathlib import Path

from PySide6.QtGui import QColor, QImage

from yolov8.gui.widgets import compare_eval_page as compare_eval_page_module
from yolov8.core import evaluator as evaluator_module
from yolov8.core.evaluator_batch import EvaluationCancelledError
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.model_evaluation_center_page import ModelEvaluationCenterPage
from yolov8.gui.utils.qss_loader import load_stylesheet


def test_compare_eval_finite_float_rejects_non_finite_values():
    convert = compare_eval_page_module.CompareEvalPage._finite_float

    assert convert("3.5") == 3.5
    assert convert(float("nan"), -1.0) == -1.0
    assert convert(float("inf"), -1.0) == -1.0
    assert convert(float("-inf"), -1.0) == -1.0


def _dark_pixel_ratio(widget, *, threshold: float = 120.0) -> float:
    image = widget.grab().toImage().convertToFormat(QImage.Format.Format_RGB32)
    dark_pixels = 0
    total_pixels = image.width() * image.height()
    for y in range(image.height()):
        for x in range(image.width()):
            color = QColor(image.pixel(x, y))
            luminance = 0.2126 * color.red() + 0.7152 * color.green() + 0.0722 * color.blue()
            dark_pixels += luminance < threshold
    return dark_pixels / max(total_pixels, 1)


def test_compare_eval_page_uses_extracted_helpers_and_sections(qtbot):
    page = compare_eval_page_module.CompareEvalPage()
    qtbot.addWidget(page)

    assert page is not None
    assert compare_eval_page_module._CompareThread.__module__.endswith(
        "compare_eval_page_helpers"
    )
    assert page._build_ui.__module__.endswith("compare_eval_page_sections")
    assert page._build_control_panel.__module__.endswith(
        "compare_eval_page_sections"
    )
    assert page._build_results_table.__module__.endswith(
        "compare_eval_page_sections"
    )
    assert page._btn.text() == "开始对比"
    assert page._model_list_lbl.text() == "（空）"


def test_compare_eval_page_support_matrix_visible(qtbot):
    page = compare_eval_page_module.CompareEvalPage()
    qtbot.addWidget(page)

    assert page._table.minimumHeight() == get_gui_int_default(
        "compare_eval_page.results_table_min_height"
    )
    assert page._support_panel.maximumHeight() == get_gui_int_default(
        "compare_eval_page.support_panel_max_height"
    )
    assert page._support_table.rowCount() > 0
    assert page._support_summary_lbl.text()
    assert page._support_table.item(0, 0).text()


def test_compare_eval_page_light_theme_uses_light_result_surfaces(qtbot, qapp):
    previous_stylesheet = qapp.styleSheet()
    qapp.setStyleSheet(load_stylesheet("command_center_light"))
    try:
        page = compare_eval_page_module.CompareEvalPage()
        qtbot.addWidget(page)
        page.resize(1000, 760)
        page.show()
        qapp.processEvents()

        assert _dark_pixel_ratio(page._table.viewport()) < 0.08
        assert _dark_pixel_ratio(page._log.viewport()) < 0.08
    finally:
        qapp.setStyleSheet(previous_stylesheet)


def test_compare_eval_page_done_populates_table_with_dynamic_metric_headers(qtbot, monkeypatch):
    page = compare_eval_page_module.CompareEvalPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        compare_eval_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
    )

    page._on_done(
        {
            "models": [
                {
                    "model_name": "a.pt",
                    "display_metrics": [("Top1", 0.91), ("Top5", 0.98), ("备用指标1", None), ("备用指标2", None)],
                    "speed": {"inference": 4.5},
                },
                {
                    "model_name": "b.pt",
                    "display_metrics": [("Top1", 0.88), ("Top5", 0.97), ("备用指标1", None), ("备用指标2", None)],
                    "speed": {"inference": 3.9},
                },
            ],
            "summary": {
                "primary_metric_label": "Top1",
                "best_primary_metric": 0.91,
                "best_primary_metric_model": "a.pt",
                "metric_columns": ["Top1", "Top5", "备用指标1", "备用指标2"],
                "fastest": 3.9,
                "fastest_model": "b.pt",
            },
        }
    )

    assert page._table.horizontalHeaderItem(1).text() == "Top1"
    assert page._table.rowCount() == 2
    assert page._table.item(0, 0).text() == "a.pt"
    assert page._table.item(0, 1).text() == "0.9100"
    assert page._table.item(1, 5).text() == "3.90"
    assert notifications[-1] == ("模型对比完成。最佳Top1: 0.9100 (a.pt)", "OK")


def test_compare_eval_center_keeps_two_result_rows_visible(qtbot, qapp, monkeypatch):
    center = ModelEvaluationCenterPage()
    qtbot.addWidget(center)
    center.resize(1180, 720)
    page = center.set_current_tab("compare")
    assert isinstance(page, compare_eval_page_module.CompareEvalPage)
    monkeypatch.setattr(
        compare_eval_page_module.ToastNotification,
        "show_message",
        lambda *_args, **_kwargs: None,
    )

    page._on_done(
        {
            "models": [
                {
                    "model_name": "a.pt",
                    "display_metrics": [("mAP50", 0.75)],
                    "speed": {"inference": 4.5},
                },
                {
                    "model_name": "b.pt",
                    "display_metrics": [("mAP50", 0.72)],
                    "speed": {"inference": 3.9},
                },
            ],
            "summary": {
                "primary_metric_label": "mAP50",
                "best_primary_metric": 0.75,
                "best_primary_metric_model": "a.pt",
                "fastest": 3.9,
                "fastest_model": "b.pt",
            },
        }
    )
    center.show()
    qapp.processEvents()

    second_row_rect = page._table.visualItemRect(page._table.item(1, 0))
    assert second_row_rect.isValid()
    assert page._table.viewport().rect().contains(second_row_rect.bottomRight())
    assert page._support_panel.height() <= get_gui_int_default(
        "compare_eval_page.support_panel_max_height"
    )


def test_compare_eval_page_feedback_uses_configured_preview_and_toast_duration(qtbot, monkeypatch):
    page = compare_eval_page_module.CompareEvalPage()
    qtbot.addWidget(page)

    defaults = {
        "compare_eval_page.toast_error_message_max_chars": 4,
        "compare_eval_page.toast_error_duration_ms": 1400,
        "compare_eval_page.toast_success_duration_ms": 1200,
    }
    monkeypatch.setattr(
        compare_eval_page_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        compare_eval_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    page._on_error("abcdefghij")

    assert "abcdefghij" in page._log.toPlainText()
    assert notifications[-1][0].endswith("abcd...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400


def test_compare_eval_page_success_toast_uses_configured_duration(qtbot, monkeypatch):
    page = compare_eval_page_module.CompareEvalPage()
    qtbot.addWidget(page)

    monkeypatch.setattr(
        compare_eval_page_module,
        "get_gui_int_default",
        lambda key: {"compare_eval_page.toast_success_duration_ms": 1200}[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        compare_eval_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    page._on_done(
        {
            "models": [
                {
                    "model_name": "a.pt",
                    "display_metrics": [("mAP50", 0.1)],
                    "speed": {"inference": 3.0},
                }
            ],
            "summary": {
                "best_primary_metric": 0.1,
                "best_primary_metric_model": "a.pt",
                "primary_metric_label": "mAP50",
                "fastest": 3.0,
            },
        }
    )

    assert notifications[-1][1] == "OK"
    assert notifications[-1][2] == 1200


def test_compare_eval_page_has_no_inline_error_preview_slices():
    source = Path(compare_eval_page_module.__file__).read_text(encoding="utf-8")

    assert "message[:50]" not in source


def test_compare_eval_page_blocks_mixed_task_models(qtbot, monkeypatch):
    page = compare_eval_page_module.CompareEvalPage()
    qtbot.addWidget(page)
    page._model_paths = ["D:/models/a.pt", "D:/models/b-cls.pt"]
    page._data_path = "data/test.yaml"

    notifications = []
    monkeypatch.setattr(
        compare_eval_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
    )

    page._on_run()

    assert page._thread is None
    assert notifications[-1][1] == "WARN"
    assert "同一任务类型" in notifications[-1][0]


def test_compare_eval_page_refresh_model_list_and_finish(qtbot):
    page = compare_eval_page_module.CompareEvalPage()
    qtbot.addWidget(page)

    page._model_paths = ["D:/models/a.pt", "D:/models/b.pt"]
    page._refresh_model_list()
    page._btn.setEnabled(False)
    page._btn.setText("对比中...")
    page._on_finished()

    assert "a.pt" in page._model_list_lbl.text()
    assert "b.pt" in page._model_list_lbl.text()
    assert page._btn.isEnabled() is True
    assert page._btn.text() == "开始对比"


class _FakeCompareThread:
    def __init__(self, *, stops_after_wait: bool):
        self.running = True
        self.stops_after_wait = stops_after_wait
        self.stop_requested = False
        self.waited = []
        self.deleted = False

    def isRunning(self):
        return self.running

    def request_stop(self):
        self.stop_requested = True

    def wait(self, timeout_ms):
        self.waited.append(timeout_ms)
        if self.stops_after_wait:
            self.running = False
        return not self.running

    def deleteLater(self):
        self.deleted = True


def test_compare_eval_page_shutdown_waits_and_releases_finished_worker(qtbot):
    page = compare_eval_page_module.CompareEvalPage()
    qtbot.addWidget(page)
    thread = _FakeCompareThread(stops_after_wait=True)
    page._thread = thread
    page._set_running_state(True)

    assert page.shutdown_background_tasks(timeout_ms=29) is True
    assert thread.stop_requested is True
    assert thread.waited == [29]
    assert thread.deleted is True
    assert page._thread is None
    assert page._btn.isEnabled() is True


def test_compare_eval_page_shutdown_retains_running_worker(qtbot):
    page = compare_eval_page_module.CompareEvalPage()
    qtbot.addWidget(page)
    thread = _FakeCompareThread(stops_after_wait=False)
    page._thread = thread

    assert page.shutdown_background_tasks(timeout_ms=13) is False
    assert thread.stop_requested is True
    assert page._thread is thread


def test_compare_eval_page_rejects_malformed_result_without_escaping_qt_slot(qtbot, monkeypatch):
    page = compare_eval_page_module.CompareEvalPage()
    qtbot.addWidget(page)
    notifications = []
    monkeypatch.setattr(
        compare_eval_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
    )

    page._on_done({"models": [], "summary": {}})

    assert page._table.rowCount() == 0
    assert page._export_btn.isEnabled() is False
    assert notifications[-1][1] == "ERROR"
    assert "未返回任何模型" in page._log.toPlainText()


def test_compare_thread_emits_cancelled_without_error(qtbot, monkeypatch):
    class _Evaluator:
        @staticmethod
        def compare_models(*_args, should_cancel, **_kwargs):
            while not should_cancel():
                compare_eval_page_module._CompareThread.msleep(2)
            raise EvaluationCancelledError("cancelled")

    monkeypatch.setattr(evaluator_module, "ModelEvaluator", _Evaluator)
    thread = compare_eval_page_module._CompareThread(
        model_paths=["a.pt", "b.pt"],
        data_path="data.yaml",
        device="cpu",
        imgsz=320,
        batch_size=1,
        workers=0,
        conf_threshold=0.001,
        iou_threshold=0.6,
        generate_plots=False,
    )
    errors = []
    thread.error_occurred.connect(errors.append)
    thread.start()
    qtbot.waitUntil(thread.isRunning, timeout=1000)

    with qtbot.waitSignal(thread.cancelled, timeout=2000):
        thread.request_stop()

    assert thread.wait(2000) is True
    assert errors == []
