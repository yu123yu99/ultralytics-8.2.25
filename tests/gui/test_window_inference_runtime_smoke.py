from datetime import datetime
from pathlib import Path

from yolov8.gui.main_window import window_inference_runtime as runtime_module


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _Config:
    def __init__(self, values=None) -> None:
        self.values = dict(values or {})

    def get(self, key, default=None):
        return self.values.get(key, default)


class _RuntimeHarness(runtime_module.WindowInferenceRuntimeMixin):
    def __init__(self, config=None) -> None:
        self._config = config or _Config()
        self._alert = None


class _Alert:
    def __init__(self) -> None:
        self.cleared = False
        self.deleted = False

    def _clear(self) -> None:
        self.cleared = True

    def deleteLater(self) -> None:
        self.deleted = True


class _RuntimePathHelper:
    def __init__(self, report_dir: Path) -> None:
        self.report_dir = report_dir

    def get_report_dir(self, create=False):
        if create:
            self.report_dir.mkdir(parents=True, exist_ok=True)
        return self.report_dir


class _LogCard:
    def __init__(self) -> None:
        self.entries = []

    def append(self, message, level):
        self.entries.append((message, level))


class _LayoutManager:
    def __init__(self) -> None:
        self.log_card = _LogCard()


class _RuntimeExportHarness(_RuntimeHarness):
    def __init__(self, exporter) -> None:
        super().__init__()
        self._exporter = exporter
        self._layout_manager = _LayoutManager()
        self.toasts = []

    def _show_runtime_toast(self, message: str, level: str, toast_name: str) -> None:
        self.toasts.append((message, level, toast_name))


class _SavingExporter:
    record_count = 1

    def __init__(self) -> None:
        self.csv_paths = []
        self.json_paths = []

    def save_csv(self, path):
        out_path = Path(path)
        self.csv_paths.append(out_path)
        out_path.write_text("timestamp,fps,count\n", encoding="utf-8")
        return out_path

    def save_json(self, path):
        out_path = Path(path)
        self.json_paths.append(out_path)
        out_path.write_text('{"frames": 1}', encoding="utf-8")
        return out_path


class _FailingExporter:
    record_count = 1

    def __init__(self) -> None:
        self.csv_paths = []

    def save_csv(self, path):
        out_path = Path(path)
        self.csv_paths.append(out_path)
        raise OSError("disk full")


class _MissingFileExporter:
    record_count = 1

    def save_csv(self, path):
        return Path(path)


class _EmptyExporter:
    record_count = 0


class _RunningThread:
    def isRunning(self):
        return True


class _RecordControlBar:
    def __init__(self) -> None:
        self.force_stop_record_ui_calls = 0

    def force_stop_record_ui(self):
        self.force_stop_record_ui_calls += 1


class _FailedStartRecorder:
    is_recording = False

    def __init__(self) -> None:
        self.start_calls = 0
        self.stop_calls = 0

    def start_recording(self):
        self.start_calls += 1
        return False

    def stop_recording(self):
        self.stop_calls += 1


class _RecordRuntimeHarness(_RuntimeHarness):
    def __init__(self, recorder) -> None:
        super().__init__()
        self._video_thread = _RunningThread()
        self._recorder = recorder
        self.control_bar = _RecordControlBar()
        self.toasts = []

    def _show_runtime_toast(self, message: str, level: str, toast_name: str) -> None:
        self.toasts.append((message, level, toast_name))


def _patch_runtime_export_defaults(monkeypatch):
    values = {
        "inference_runtime.export_file_prefix": "export_",
        "inference_runtime.export_timestamp_format": "%Y%m%d_%H%M%S",
        "inference_runtime.export_dialog_title": "Export results",
        "inference_runtime.export_filters": "CSV (*.csv);;JSON (*.json)",
        "inference_runtime.export_csv_extension": ".csv",
        "inference_runtime.export_json_extension": ".json",
    }
    monkeypatch.setattr(
        runtime_module,
        "get_gui_default",
        lambda key: values[key],
        raising=False,
    )


def test_inference_runtime_uses_configured_defaults(monkeypatch):
    values = {
        "inference_runtime.alert_threshold": 17,
        "inference_runtime.toast_start_duration_ms": 1200,
        "inference_runtime.toast_stop_duration_ms": 1300,
        "inference_runtime.toast_error_duration_ms": 4100,
        "inference_runtime.toast_warning_duration_ms": 2400,
        "inference_runtime.toast_success_duration_ms": 1800,
        "inference_runtime.toast_message_max_chars": 12,
    }
    monkeypatch.setattr(
        runtime_module,
        "get_gui_int_default",
        lambda key: values[key],
        raising=False,
    )

    harness = _RuntimeHarness(_Config({"detection.alert_threshold": ""}))
    assert harness._resolve_alert_threshold() == 17

    harness = _RuntimeHarness(_Config({"detection.alert_threshold": "8"}))
    assert harness._resolve_alert_threshold() == 8

    assert harness._runtime_toast_duration_ms("start") == 1200
    assert harness._runtime_toast_duration_ms("stop") == 1300
    assert harness._runtime_toast_duration_ms("error") == 4100
    assert harness._runtime_toast_duration_ms("warning") == 2400
    assert harness._runtime_toast_duration_ms("success") == 1800
    assert harness._runtime_message_preview("abcdefghijklmnopqrstuvwxyz") == "abcdefghijkl"


def test_runtime_toast_helper_passes_configured_duration(monkeypatch):
    values = {
        "inference_runtime.alert_threshold": 17,
        "inference_runtime.toast_start_duration_ms": 1200,
        "inference_runtime.toast_stop_duration_ms": 1300,
        "inference_runtime.toast_error_duration_ms": 4100,
        "inference_runtime.toast_warning_duration_ms": 2400,
        "inference_runtime.toast_success_duration_ms": 1800,
        "inference_runtime.toast_message_max_chars": 12,
    }
    monkeypatch.setattr(
        runtime_module,
        "get_gui_int_default",
        lambda key: values[key],
        raising=False,
    )
    calls = []
    monkeypatch.setattr(
        runtime_module.ToastNotification,
        "show_message",
        staticmethod(
            lambda message, level="INFO", duration_ms=None: calls.append(
                (message, level, duration_ms)
            )
        ),
    )

    _RuntimeHarness()._show_runtime_toast("推理线程已启动", "OK", "start")

    assert calls == [("推理线程已启动", "OK", 1200)]


def test_runtime_alert_cleanup_clears_and_releases_overlay():
    harness = _RuntimeHarness()
    alert = _Alert()
    harness._alert = alert

    harness._cleanup_alert_overlay()

    assert alert.cleared is True
    assert alert.deleted is True
    assert harness._alert is None


def test_runtime_screenshot_and_export_names_use_configured_defaults(monkeypatch):
    string_values = {
        "inference_runtime.screenshot_file_prefix": "shot_",
        "inference_runtime.screenshot_timestamp_format": "%Y%m%d_%H%M%S_%f",
        "inference_runtime.screenshot_file_extension": ".jpg",
        "inference_runtime.export_file_prefix": "export_",
        "inference_runtime.export_timestamp_format": "%Y-%m-%d_%H-%M",
        "inference_runtime.export_dialog_title": "导出推理结果",
        "inference_runtime.export_filters": "JSON 文件 (*.json);;CSV 文件 (*.csv)",
    }
    int_values = {
        "inference_runtime.screenshot_timestamp_max_chars": 13,
    }
    monkeypatch.setattr(
        runtime_module,
        "get_gui_default",
        lambda key: string_values[key],
        raising=False,
    )
    monkeypatch.setattr(
        runtime_module,
        "get_gui_int_default",
        lambda key: int_values[key],
        raising=False,
    )

    moment = datetime(2026, 7, 8, 15, 30, 45, 123456)
    harness = _RuntimeHarness()

    assert harness._runtime_screenshot_timestamp(moment) == "20260708_1530"
    assert harness._runtime_screenshot_filename(moment) == "shot_20260708_1530.jpg"
    assert harness._runtime_export_timestamp(moment) == "2026-07-08_15-30"
    assert harness._runtime_export_default_name(moment) == "export_2026-07-08_15-30"
    assert harness._runtime_export_dialog_title() == "导出推理结果"
    assert harness._runtime_export_filters() == "JSON 文件 (*.json);;CSV 文件 (*.csv)"


def test_runtime_export_results_appends_suffix_from_selected_filter(monkeypatch, tmp_path):
    _patch_runtime_export_defaults(monkeypatch)
    monkeypatch.setattr(
        runtime_module,
        "get_path_helper",
        lambda: _RuntimePathHelper(tmp_path / "reports"),
    )
    monkeypatch.setattr(
        runtime_module.QFileDialog,
        "getSaveFileName",
        lambda *args: (str(tmp_path / "manual_export"), "JSON (*.json)"),
    )
    exporter = _SavingExporter()
    harness = _RuntimeExportHarness(exporter)

    harness._on_export_results()

    assert exporter.json_paths == [tmp_path / "manual_export.json"]
    assert exporter.csv_paths == []
    assert harness.toasts[-1][1:] == ("OK", "success")
    assert harness._layout_manager.log_card.entries[-1][1] == "OK"


def test_runtime_export_results_reports_save_errors(monkeypatch, tmp_path):
    _patch_runtime_export_defaults(monkeypatch)
    monkeypatch.setattr(
        runtime_module,
        "get_path_helper",
        lambda: _RuntimePathHelper(tmp_path / "reports"),
    )
    monkeypatch.setattr(
        runtime_module.QFileDialog,
        "getSaveFileName",
        lambda *args: (str(tmp_path / "broken_export"), "CSV (*.csv)"),
    )
    exporter = _FailingExporter()
    harness = _RuntimeExportHarness(exporter)

    harness._on_export_results()

    assert exporter.csv_paths == [tmp_path / "broken_export.csv"]
    assert harness.toasts[-1][1:] == ("ERROR", "error")
    assert harness._layout_manager.log_card.entries[-1][1] == "ERROR"


def test_runtime_export_results_rejects_empty_session_before_dialog(monkeypatch):
    _patch_runtime_export_defaults(monkeypatch)
    monkeypatch.setattr(
        runtime_module.QFileDialog,
        "getSaveFileName",
        lambda *args: (_ for _ in ()).throw(AssertionError("dialog should not open")),
    )
    harness = _RuntimeExportHarness(_EmptyExporter())

    harness._on_export_results()

    assert harness.toasts[-1] == (
        "导出失败: 没有可导出的推理记录",
        "WARN",
        "warning",
    )
    assert harness._layout_manager.log_card.entries[-1][1] == "WARN"


def test_runtime_export_results_rejects_missing_output_file(monkeypatch, tmp_path):
    _patch_runtime_export_defaults(monkeypatch)
    monkeypatch.setattr(
        runtime_module,
        "get_path_helper",
        lambda: _RuntimePathHelper(tmp_path / "reports"),
    )
    monkeypatch.setattr(
        runtime_module.QFileDialog,
        "getSaveFileName",
        lambda *args: (str(tmp_path / "missing_export"), "CSV (*.csv)"),
    )
    harness = _RuntimeExportHarness(_MissingFileExporter())

    harness._on_export_results()

    assert harness.toasts[-1][1:] == ("ERROR", "error")
    assert "未生成有效导出文件" in harness.toasts[-1][0]
    assert harness._layout_manager.log_card.entries[-1][1] == "ERROR"


def test_runtime_record_toggle_recovers_ui_when_start_fails():
    recorder = _FailedStartRecorder()
    harness = _RecordRuntimeHarness(recorder)

    harness._on_record_toggle()

    assert recorder.start_calls == 1
    assert recorder.stop_calls == 0
    assert harness.control_bar.force_stop_record_ui_calls == 1
    assert harness.toasts[-1][1:] == ("ERROR", "error")


def test_inference_runtime_source_avoids_magic_defaults():
    source = (
        PROJECT_ROOT / "yolov8" / "gui" / "main_window" / "window_inference_runtime.py"
    ).read_text(encoding="utf-8")
    assert 'detection.alert_threshold", 10' not in source
    assert "msg[:40]" not in source
    assert source.count("ToastNotification.show_message(") == 1
    assert 'strftime("%Y%m%d_%H%M%S_%f")[:22]' not in source
    assert 'f"screenshot_{ts}.png"' not in source
    assert 'f"inference_{datetime.now().strftime' not in source
    assert '"CSV 文件 (*.csv);;JSON 文件 (*.json)"' not in source
    assert '"导出检测结果"' not in source
