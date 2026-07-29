from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import cv2
import pytest
from PySide6.QtCore import QObject, Signal

from yolov8.core.hardware_watchdog import HardwareWatchdog
from yolov8.core.twin_websocket_streamer import TwinWebSocketStreamer
from yolov8.gui.core import video_thread as video_thread_module
from yolov8.gui.dialogs import batch_process_dialog as batch_dialog_module
from yolov8.gui.main_window import window as main_window_module
from yolov8.gui.widgets import rtsp_manager_page as rtsp_manager_page_module
from yolov8.gui.widgets import train_page as train_page_module
from yolov8.gui.widgets import validate_page as validate_page_module
from yolov8.gui.widgets import validate_page_helpers as validate_helpers_module
from yolov8.gui.widgets.track_page import TrackPage
from yolov8.gui.widgets.track_page_helpers import _TrackThread
from yolov8.utils.inference_config import build_inference_params
from yolov8.utils.ops_validation_reports import generate_validation_report_bundle

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_IMAGE = PROJECT_ROOT / "data" / "samples" / "bus.jpg"
SAMPLE_VIDEO = PROJECT_ROOT / "data" / "samples" / "bus.mp4"
MODEL_PATH = PROJECT_ROOT / "yolov8" / "weights" / "yolov8n.pt"


@pytest.fixture(autouse=True)
def _isolate_background_services(monkeypatch):
    monkeypatch.setattr(HardwareWatchdog, "_watch_loop", lambda self: None)
    monkeypatch.setattr(HardwareWatchdog, "_init_nvml", lambda self: None)
    monkeypatch.setattr(HardwareWatchdog, "_shutdown_nvml", lambda self: None)
    monkeypatch.setattr(TwinWebSocketStreamer, "start", lambda self: True)
    monkeypatch.setattr(TwinWebSocketStreamer, "stop", lambda self: None)
    monkeypatch.setattr(
        TwinWebSocketStreamer,
        "push_frame",
        lambda *_, **__: None,
    )


class _WorkflowConfig:
    def __init__(self, tmp_path: Path) -> None:
        self.values = {
            "prediction.model_path": str(MODEL_PATH),
            "prediction.conf": 0.25,
            "prediction.iou": 0.45,
            "prediction.imgsz": 320,
            "prediction.device": "cpu",
            "prediction.half_precision": False,
            "video.frame_skip": 0,
            "video.max_fps": 0,
            "paths.temp": str(tmp_path / "temp"),
            "gui.batch_processing.recursive_input": True,
            "gui.batch_processing.output_suffix": "_pred",
            "gui.batch_processing.preserve_input_tree": True,
            "training.model_path": str(MODEL_PATH),
            "training.epochs": 1,
            "training.batch_size": 1,
            "training.imgsz": 320,
            "training.device": "cpu",
            "training.workers": 0,
            "training.cache": False,
            "training.use_subprocess_windows": False,
            "training.name": "gui-smoke",
            "paths.data_config": "",
            "validation.imgsz": 320,
            "validation.batch": 1,
            "validation.device": "cpu",
            "validation.conf": 0.25,
            "validation.iou": 0.45,
            "validation.plots": False,
            "validation.save_json": False,
            "validation.workers": 0,
        }
        self.saved = False
        self.set_calls: list[tuple[str, object]] = []

    def get(self, key: str, default=None):
        return self.values.get(key, default)

    def set(self, key: str, value) -> None:
        self.values[key] = value
        self.set_calls.append((key, value))

    def save(self) -> None:
        self.saved = True

    def get_model_path(self, default: str = "yolov8/weights/yolov8n.pt") -> str:
        return str(self.values.get("prediction.model_path", default))

    def set_model_path(self, model_path: str) -> None:
        self.set("prediction.model_path", model_path)

    def get_training_model_path(
        self, default: str = "yolov8/weights/yolov8n.pt"
    ) -> str:
        return str(self.values.get("training.model_path", default))

    def get_prediction_params(self, **overrides):
        return build_inference_params(self, **overrides)


class _ScreenshotPathHelper:
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir

    def get_webcam_screenshot_dir(self, create: bool = True) -> Path:
        if create:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        return self.output_dir


def _require_real_assets() -> None:
    missing = [
        path for path in (SAMPLE_IMAGE, SAMPLE_VIDEO, MODEL_PATH) if not path.exists()
    ]
    if missing:
        pytest.skip(f"缺少真实主流程验证资源: {missing}")


def _make_short_video(tmp_path: Path, frame_count: int = 3) -> Path:
    _require_real_assets()
    frame = cv2.imread(str(SAMPLE_IMAGE))
    assert frame is not None
    frame = cv2.resize(frame, (320, 240))
    out_path = tmp_path / "short_bus.mp4"
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        8.0,
        (frame.shape[1], frame.shape[0]),
    )
    assert writer.isOpened()
    for _ in range(frame_count):
        writer.write(frame)
    writer.release()
    assert out_path.exists()
    return out_path


def _disable_main_window_background(monkeypatch) -> None:
    monkeypatch.setattr(
        main_window_module.MainWindow,
        "_setup_startup_health_check",
        lambda self: None,
    )
    monkeypatch.setattr(
        main_window_module.MainWindow,
        "_setup_ops_policy_schedule_runner",
        lambda self: None,
    )
    monkeypatch.setattr(
        main_window_module.MainWindow,
        "_setup_tray",
        lambda self: None,
    )


def test_image_detection_main_window_real_result_saved_and_logged(
    qtbot, monkeypatch, tmp_path
):
    _require_real_assets()
    config = _WorkflowConfig(tmp_path)
    _disable_main_window_background(monkeypatch)
    monkeypatch.setattr(video_thread_module, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(
        main_window_module.ToastNotification,
        "show_message",
        staticmethod(lambda *_, **__: None),
    )
    monkeypatch.setattr(
        main_window_module,
        "get_path_helper",
        lambda: _ScreenshotPathHelper(tmp_path / "screenshots"),
    )

    window = main_window_module.MainWindow()
    qtbot.addWidget(window)

    window._on_start_requested(str(SAMPLE_IMAGE))
    thread = window._video_thread
    assert thread is not None

    with qtbot.waitSignal(thread.finished, timeout=120000):
        pass

    pixmap = window.video_display.current_pixmap()
    assert pixmap is not None and not pixmap.isNull()
    assert int(window.status_bar._count_label.text().split()[-1]) >= 1

    window._on_screenshot()
    window._layout_manager.log_card.flush_now()
    saved = list((tmp_path / "screenshots").glob("screenshot_*.png"))

    assert saved and saved[0].stat().st_size > 0
    assert str(saved[0]) in window._layout_manager.log_card._log_edit.toPlainText()
    assert not thread.isRunning()


def test_video_analysis_track_thread_real_short_video_updates_page_and_stops(
    qtbot, monkeypatch, tmp_path
):
    _require_real_assets()
    config = _WorkflowConfig(tmp_path)
    short_video = _make_short_video(tmp_path)
    monkeypatch.setattr(
        "yolov8.gui.widgets.track_page_helpers.GUIConfigManager", lambda: config
    )

    page = TrackPage()
    qtbot.addWidget(page)
    frames = []
    stats = []
    errors = []
    statuses = []
    thread = _TrackThread(
        source=str(short_video),
        model_path=str(MODEL_PATH),
        tracker="bytetrack",
        conf=0.25,
        iou=0.45,
        parent=page,
    )
    thread.frame_ready.connect(frames.append)
    thread.frame_ready.connect(page._on_frame)
    thread.stats_updated.connect(stats.append)
    thread.stats_updated.connect(page._on_stats)
    thread.status_changed.connect(statuses.append)
    thread.error_occurred.connect(errors.append)
    thread.error_occurred.connect(page._on_error)
    thread.finished.connect(page._on_finished)

    thread.start()
    with qtbot.waitSignal(thread.finished, timeout=120000):
        pass

    assert not errors
    assert frames
    assert stats
    assert any(item.get("count", 0) >= 1 for item in stats)
    assert statuses[0]
    assert not thread.isRunning()
    assert "bytetrack" in page._stat_type.text()


def test_batch_inference_thread_real_images_outputs_and_failures(monkeypatch, tmp_path):
    _require_real_assets()
    config = _WorkflowConfig(tmp_path)
    monkeypatch.setattr(batch_dialog_module, "GUIConfigManager", lambda: config)

    source_dir = tmp_path / "batch_images"
    source_dir.mkdir()
    image_a = source_dir / "bus_a.jpg"
    image_b = source_dir / "bus_b.jpg"
    nested_a = source_dir / "camera_a" / "bus.jpg"
    nested_b = source_dir / "camera_b" / "bus.jpg"
    nested_a.parent.mkdir()
    nested_b.parent.mkdir()
    shutil.copy2(SAMPLE_IMAGE, image_a)
    shutil.copy2(SAMPLE_IMAGE, image_b)
    shutil.copy2(SAMPLE_IMAGE, nested_a)
    shutil.copy2(SAMPLE_IMAGE, nested_b)
    invalid = source_dir / "not_an_image.txt"
    invalid.write_text("bad input", encoding="utf-8")

    output_dir = tmp_path / "batch_out"
    thread = batch_dialog_module.BatchProcessThread(
        model_path=str(MODEL_PATH),
        files=[str(image_a), str(invalid), str(image_b), str(nested_a), str(nested_b)],
        output_dir=str(output_dir),
        source_root=str(source_dir),
    )
    progress = []
    summaries = []
    thread.progress_changed.connect(progress.append)
    thread.summary_ready.connect(summaries.append)

    thread.run()

    assert progress[-1] == 100
    assert summaries[-1]["processed"] == 4
    assert summaries[-1]["failed"] == 1
    assert len(thread.outputs) == 4
    for output in thread.outputs:
        assert Path(output).exists()
        assert Path(output).stat().st_size > 0
    assert (output_dir / "camera_a" / "bus_pred.jpg").exists()
    assert (output_dir / "camera_b" / "bus_pred.jpg").exists()
    assert thread.failures[0]["file"] == str(invalid)


class _FakeTrainWorker(QObject):
    epoch_done = Signal(int, float, float)
    batch_progress = Signal(int, int, int, int, float, float, str)
    log_line = Signal(str, str)
    new_line = Signal(str)
    overwrite_line = Signal(str)
    artifacts_ready = Signal(dict)
    error = Signal(str)
    finished = Signal()

    captured: dict = {}

    def __init__(self, **kwargs):
        super().__init__()
        _FakeTrainWorker.captured = dict(kwargs)

    def request_stop(self) -> None:
        self.log_line.emit("stop requested", "WARN")

    def run(self) -> None:
        self.log_line.emit("dry-run worker started", "INFO")
        self.batch_progress.emit(1, 1, 1, 1, 0.12, 0.001, "train")
        self.epoch_done.emit(1, 0.12, 0.08)
        self.artifacts_ready.emit(
            {
                "primary_rel_path": "yolov8/weights/gui_smoke_best.pt",
                "copied_rel_paths": ["yolov8/weights/gui_smoke_best.pt"],
            }
        )
        self.finished.emit()


def test_model_training_light_smoke_starts_thread_reads_params_and_updates_state(
    qtbot, monkeypatch, tmp_path
):
    _require_real_assets()
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames: [object]\n",
        encoding="utf-8",
    )
    config = _WorkflowConfig(tmp_path)
    config.values["paths.data_config"] = str(data_yaml)

    monkeypatch.setattr(train_page_module, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(train_page_module, "_TrainWorker", _FakeTrainWorker)
    monkeypatch.setattr(
        "yolov8.utils.ops_feature_hub.check_training_resource_guard",
        lambda: SimpleNamespace(allowed=True, issues=[]),
    )
    monkeypatch.setattr(
        "yolov8.gui.widgets.toast_notification.ToastNotification.show_message",
        staticmethod(lambda *_, **__: None),
    )

    page = train_page_module.TrainPage()
    qtbot.addWidget(page)
    page._data_yaml_path = str(data_yaml)
    page._dataset_lbl.setText(data_yaml.name)
    page._model_pt_path = str(MODEL_PATH)
    page._model_lbl.setText(MODEL_PATH.name)
    page._should_use_subprocess_training = lambda: False

    page._start_train()

    qtbot.waitUntil(
        lambda: page._status_lbl.objectName() == "StatusDone", timeout=10000
    )
    page._log.flush_now()

    assert _FakeTrainWorker.captured["data_yaml"] == str(data_yaml)
    assert _FakeTrainWorker.captured["model_pt"] == str(MODEL_PATH)
    assert page._progress_bar.value() == page._progress_bar.maximum()
    assert (
        "training.model_path",
        "yolov8/weights/gui_smoke_best.pt",
    ) in config.set_calls
    assert config.saved is True
    assert "dry-run worker started" in page._log._log_edit.toPlainText()


def test_performance_evaluation_thread_and_report_bundle_smoke(
    qtbot, monkeypatch, tmp_path
):
    _require_real_assets()
    config = _WorkflowConfig(tmp_path)
    result_payload = {
        "task_type": "detect",
        "mAP50": 0.81,
        "mAP50-95": 0.56,
        "Precision": 0.78,
        "Recall": 0.74,
        "primary_metric_label": "mAP50",
    }
    captured_val_kwargs = {}

    class _FakeModel:
        def val(self, **kwargs):
            captured_val_kwargs.update(kwargs)
            return object()

    monkeypatch.setattr(validate_helpers_module, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(
        validate_helpers_module,
        "load_yolo_family_model",
        lambda model_path: (
            _FakeModel(),
            SimpleNamespace(
                supports_val=True,
                loader_name="FakeYOLO",
                task_type="detect",
                family="ultralytics",
                version="8.4.19",
                task_label="detect",
            ),
        ),
    )
    monkeypatch.setattr(
        validate_helpers_module,
        "extract_validation_metrics",
        lambda metrics, **kwargs: dict(
            result_payload, model_loader=kwargs.get("model_loader", "")
        ),
    )

    thread = validate_helpers_module._ValidateThread(
        str(MODEL_PATH), str(tmp_path / "data.yaml")
    )
    results = []
    progress = []
    thread.result_ready.connect(results.append)
    thread.progress_changed.connect(
        lambda value, message: progress.append((value, message))
    )
    thread.run()

    assert results and results[-1]["Recall"] == 0.74
    assert progress[-1][0] == 100
    assert captured_val_kwargs["imgsz"] == 320
    assert captured_val_kwargs["batch"] == 1

    saved_records = []
    monkeypatch.setattr(validate_page_module, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(
        validate_page_module,
        "find_preferred_trained_model",
        lambda _cfg: str(MODEL_PATH),
    )
    monkeypatch.setattr(
        validate_page_module,
        "record_model_validation_result",
        lambda model_path, data_path, result: saved_records.append(
            (model_path, data_path, result)
        ),
    )
    monkeypatch.setattr(
        validate_page_module,
        "generate_validation_report_bundle",
        lambda model_path, data_path, result: generate_validation_report_bundle(
            model_path,
            data_path,
            result,
            output_dir=tmp_path / "reports",
            project_root=PROJECT_ROOT,
        ),
    )
    monkeypatch.setattr(
        "yolov8.gui.widgets.toast_notification.ToastNotification.show_message",
        staticmethod(lambda *_, **__: None),
    )

    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    page._data_path = str(tmp_path / "data.yaml")
    page._on_result(results[-1])

    assert saved_records
    assert page._result_labels["mAP50"].text() == "0.8100"
    assert page._result_labels["Recall"].text() == "0.7400"
    assert page._last_report_bundle is not None
    for attr in ("markdown_path", "html_path", "json_path"):
        path = Path(getattr(page._last_report_bundle, attr))
        assert path.exists() and path.stat().st_size > 0


def test_realtime_stream_local_video_and_invalid_source_reconnect(
    qtbot, monkeypatch, tmp_path
):
    _require_real_assets()
    short_video = _make_short_video(tmp_path)
    from yolov8.core import rtsp_stream_manager as manager_module

    manager = manager_module.RTSPStreamManager()
    manager.add_stream("local", str(short_video), label="Local fixture", fps_target=30)
    assert manager.start_stream("local") is True
    startup_timeout_ms = int((manager.rtsp_startup_timeout_sec + 5.0) * 1000)
    try:
        qtbot.waitUntil(
            lambda: manager.get_frame("local") is not None,
            timeout=startup_timeout_ms,
        )
        frame = manager.get_frame("local")
        assert frame is not None and frame.shape[0] > 0 and frame.shape[1] > 0
    finally:
        manager.stop_stream("local")
    assert manager.get_status()[0]["is_running"] is False

    monkeypatch.setattr(manager_module, "_BACKOFF_BASE_SEC", 0.05)
    monkeypatch.setattr(manager_module, "_BACKOFF_MAX_SEC", 0.05)
    invalid_manager = manager_module.RTSPStreamManager()
    invalid_manager.add_stream(
        "bad", str(tmp_path / "missing.mp4"), label="Broken source", fps_target=30
    )
    assert invalid_manager.start_stream("bad") is False
    bad_status = invalid_manager.get_status()[0]
    assert "本地源文件不存在" in bad_status["error_msg"]
    assert bad_status["is_reconnecting"] is False
    assert bad_status["reconnect_count"] == 0
    invalid_manager.stop_stream("bad")

    monkeypatch.setattr(
        rtsp_manager_page_module.QTimer,
        "singleShot",
        lambda *_args, **_kwargs: None,
    )
    page = rtsp_manager_page_module.RTSPManagerPage()
    qtbot.addWidget(page)
    page._manager = invalid_manager
    page._refresh_status_table()

    assert page._status_table.rowCount() == 1
    assert page._status_table.item(0, 2).text().endswith("missing.mp4")
