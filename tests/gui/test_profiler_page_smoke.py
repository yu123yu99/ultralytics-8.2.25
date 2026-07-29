from types import SimpleNamespace

from yolov8.gui.widgets import gui_defaults as gui_defaults_module
from yolov8.gui.widgets import profiler_page as profiler_page_module
from yolov8.optimization import layer_profiler_engine as profiler_engine_module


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
                    "image_sizes": [320, 640, 1280],
                    "default_imgsz": 1280,
                    "repeat_count": 23,
                    "repeat_min": 1,
                    "repeat_max": 50,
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
    assert page._stop_btn.isEnabled() is False


def test_profiler_page_done_populates_summary_and_table(qtbot, monkeypatch):
    page = profiler_page_module.ProfilerPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        profiler_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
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


class _FakeProfilerThread:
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


def test_profiler_page_shutdown_waits_and_releases_finished_worker(qtbot):
    page = profiler_page_module.ProfilerPage()
    qtbot.addWidget(page)
    thread = _FakeProfilerThread(stops_after_wait=True)
    page._thread = thread
    page._set_running_state(True)

    assert page.shutdown_background_tasks(timeout_ms=37) is True
    assert thread.stop_requested is True
    assert thread.waited == [37]
    assert thread.deleted is True
    assert page._thread is None
    assert page._btn.isEnabled() is True


def test_profiler_page_shutdown_retains_running_worker(qtbot):
    page = profiler_page_module.ProfilerPage()
    qtbot.addWidget(page)
    thread = _FakeProfilerThread(stops_after_wait=False)
    page._thread = thread

    assert page.shutdown_background_tasks(timeout_ms=11) is False
    assert thread.stop_requested is True
    assert page._thread is thread


def test_profiler_page_rejects_malformed_result_without_escaping_qt_slot(qtbot, monkeypatch):
    page = profiler_page_module.ProfilerPage()
    qtbot.addWidget(page)
    notifications = []
    monkeypatch.setattr(
        profiler_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
    )

    page._on_done([])

    assert page._table.rowCount() == 0
    assert page._export_btn.isEnabled() is False
    assert notifications[-1][1] == "ERROR"
    assert "未返回有效" in page._status_lbl.text()


def test_profiler_thread_emits_cancelled_without_error(qtbot, monkeypatch):
    def profile_model(*_args, should_cancel, **_kwargs):
        while not should_cancel():
            profiler_engine_module.ProfilerThread.msleep(2)
        raise profiler_engine_module.ProfilingCancelledError("cancelled")

    monkeypatch.setattr(profiler_engine_module, "profile_model", profile_model)
    thread = profiler_engine_module.ProfilerThread(
        model_path="model.pt",
        input_size=(1, 3, 8, 8),
        warmup=0,
        repeat=1,
        device_str="cpu",
    )
    errors = []
    thread.error.connect(errors.append)
    thread.start()
    qtbot.waitUntil(thread.isRunning, timeout=1000)

    with qtbot.waitSignal(thread.cancelled, timeout=2000):
        thread.request_stop()

    assert thread.wait(2000) is True
    assert errors == []
