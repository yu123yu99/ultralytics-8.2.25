import json
from pathlib import Path
from types import SimpleNamespace

from PySide6.QtCore import Qt

from yolov8.gui.widgets import validate_page as validate_page_module
from yolov8.gui.widgets import validate_page_helpers as validate_helpers_module
from yolov8.gui.widgets import validate_page_run as validate_page_run_module
from yolov8.core.hard_example_export import ValidationImageSample
from yolov8.utils.common import path as path_module
from yolov8.utils.yolo_legacy_runtime import LegacyRuntimeInfo, LegacyValResult


class _SupportProfileStub:
    def __init__(
        self,
        version: str,
        task_label: str,
        enabled: set[str],
        reason: str = "",
        notes=None,
        *,
        family: str = "",
        task_type: str = "",
    ):
        self.version = version
        self.task_label = task_label
        self._enabled = set(enabled)
        self._reason = reason
        self.notes = list(notes or [])
        self.family = family
        self.task_type = task_type

    def capability_enabled(self, capability: str) -> bool:
        return capability in self._enabled

    def capability_reason(self, capability: str) -> str:
        return "" if capability in self._enabled else self._reason


def test_attach_modern_validation_metadata_uses_runtime_save_dir(tmp_path):
    metrics_dir = tmp_path / "metrics-output"
    validator_dir = tmp_path / "validator-output"
    model = SimpleNamespace(validator=SimpleNamespace(save_dir=validator_dir))

    payload = validate_helpers_module._attach_modern_validation_metadata(
        {}, SimpleNamespace(save_dir=metrics_dir), model
    )
    fallback_payload = validate_helpers_module._attach_modern_validation_metadata(
        {}, SimpleNamespace(), model
    )

    assert Path(payload["validation_save_dir"]) == metrics_dir.resolve()
    assert Path(fallback_payload["validation_save_dir"]) == validator_dir.resolve()


def test_validate_page_uses_extracted_helpers_and_sections(qtbot):
    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)

    assert page is not None
    assert validate_page_module._ValidateThread.__module__.endswith(
        "validate_page_helpers"
    )
    assert validate_page_module._ValidateThread.run.__qualname__ == "_ValidateThread.run"
    assert validate_page_module._MisDetectExportThread.__module__.endswith(
        "validate_page_helpers"
    )
    assert page._build_ui.__module__.endswith("validate_page_sections")
    assert page._create_report_center_dialog.__module__.endswith(
        "validate_page_sections"
    )
    assert page._btn_val.text() == "开始验证"
    assert "mAP50" in page._result_labels
    assert page._support_panel.objectName() == "Card"
    assert page._support_table.verticalHeader().isHidden()


def test_validate_page_shutdown_waits_for_workers_and_releases_references(qtbot):
    class _Worker:
        def __init__(self, *, export=False):
            self.running = True
            self.requested = False
            self.wait_calls = []
            self.export = export

        def isRunning(self):
            return self.running

        def requestInterruption(self):
            self.requested = True

        def request_stop(self):
            self.requested = True

        def wait(self, timeout):
            self.wait_calls.append(timeout)
            self.running = False
            return True

    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    validation_worker = _Worker()
    export_worker = _Worker(export=True)
    page._thread = validation_worker
    page._export_thread = export_worker

    assert page.shutdown_background_tasks(timeout_ms=100) is True
    assert validation_worker.requested is True
    assert export_worker.requested is True
    assert validation_worker.wait_calls
    assert export_worker.wait_calls
    assert page._thread is None
    assert page._export_thread is None


def test_validate_page_shutdown_retains_running_worker_after_timeout(qtbot):
    class _Worker:
        requested = False

        @staticmethod
        def isRunning():
            return True

        def requestInterruption(self):
            self.requested = True

        @staticmethod
        def wait(_timeout):
            return False

    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    worker = _Worker()
    page._thread = worker

    assert page.shutdown_background_tasks(timeout_ms=0) is False
    assert worker.requested is True
    assert page._thread is worker


def test_validate_page_close_does_not_require_shutdown_timeout_without_workers(qtbot, monkeypatch):
    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    monkeypatch.setattr(page._config, "get", lambda _key, default=None: default)

    assert page.close() is True


def test_validate_page_invalid_shutdown_timeout_keeps_running_worker_attached(qtbot, monkeypatch):
    class _Worker:
        requested = False

        @staticmethod
        def isRunning():
            return True

        def requestInterruption(self):
            self.requested = True

        @staticmethod
        def wait(_timeout):
            raise AssertionError("invalid timeout must not enter a blocking wait")

    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    worker = _Worker()
    page._thread = worker
    monkeypatch.setattr(page._config, "get", lambda _key, default=None: "invalid")

    assert page.shutdown_background_tasks() is False
    assert worker.requested is True
    assert page._thread is worker


def test_validate_page_running_export_button_requests_stop(qtbot):
    class _Worker:
        requested = False

        @staticmethod
        def isRunning():
            return True

        def request_stop(self):
            self.requested = True

    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    worker = _Worker()
    page._export_thread = worker

    page._on_export_start()

    assert worker.requested is True
    assert page._btn_export.isEnabled() is False
    assert page._btn_export.text() == "正在停止..."

    page._on_export_thread_finished()
    assert page._btn_export.isEnabled() is True
    assert page._btn_export.text() == "导出漏检图片"


def test_validate_page_hard_export_requires_ultralytics_detection_profile(qtbot):
    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    page._capability_profile = SimpleNamespace(
        task_type="detect",
        loader_name="LegacyRuntimeBridge",
        capability_enabled=lambda _name: True,
    )

    assert page._can_export_hard_examples() is False

    page._capability_profile.loader_name = "YOLO"
    assert page._can_export_hard_examples() is True


def test_hard_export_reports_partial_result_without_false_success(
    qtbot, monkeypatch, tmp_path
):
    del qtbot
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    good_image = images / "good.jpg"
    bad_image = images / "bad.jpg"
    good_image.write_bytes(b"good")
    bad_image.write_bytes(b"bad")
    good_label = labels / "good.txt"
    bad_label = labels / "bad.txt"
    good_label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    bad_label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    samples = [
        ValidationImageSample(bad_image, bad_label, Path("bad.jpg")),
        ValidationImageSample(good_image, good_label, Path("good.jpg")),
    ]

    class _Model:
        def __init__(self):
            self.loaded = []
            self.released = False

        def load(self, path, *, device=None):
            self.loaded.append((path, device))

        @staticmethod
        def predict(*, source, **_kwargs):
            if Path(source).name == "bad.jpg":
                raise RuntimeError("decode failed")
            return [SimpleNamespace(boxes=None, orig_shape=(100, 100))]

        def release(self):
            self.released = True

    monkeypatch.setattr(
        validate_helpers_module,
        "resolve_validation_image_samples",
        lambda _path: samples,
    )
    monkeypatch.setattr(
        validate_helpers_module, "infer_model_family", lambda _path: "yolov8"
    )
    monkeypatch.setattr(
        validate_helpers_module,
        "resolve_validation_device",
        lambda *_args: "cpu",
    )
    runtime = _Model()

    output_dir = tmp_path / "output"
    partial: list[tuple[str, int, int, str]] = []
    successes: list[tuple[str, int]] = []
    errors: list[str] = []
    thread = validate_helpers_module._MisDetectExportThread(
        model_path="demo.pt",
        data_config="data.yaml",
        output_dir=str(output_dir),
        iou_threshold=0.5,
        conf_threshold=0.25,
        max_export=0,
        runtime_factory=lambda _config: runtime,
    )
    thread.partial_result.connect(
        lambda output, count, failed, report: partial.append(
            (output, count, failed, report)
        )
    )
    thread.finished_ok.connect(
        lambda output, count: successes.append((output, count))
    )
    thread.error_occurred.connect(errors.append)

    thread.run()

    assert successes == []
    assert errors == []
    assert partial and partial[0][1:3] == (1, 1)
    report = json.loads(Path(partial[0][3]).read_text(encoding="utf-8"))
    assert report["status"] == "partial"
    assert report["processed_images"] == 1
    assert report["failed_images"] == 1
    assert report["failures"][0]["image"].endswith("bad.jpg")
    assert (output_dir / "images" / "good.jpg").read_bytes() == b"good"
    assert (output_dir / "labels" / "good.txt").is_file()
    assert runtime.loaded == [("demo.pt", "cpu")]
    assert runtime.released is True


def test_validate_thread_uses_validation_config(monkeypatch):
    class _DummyConfig:
        def get(self, key: str, default=None):
            mapping = {
                "validation.imgsz": 704,
                "validation.batch": 5,
                "validation.device": "cpu",
                "validation.conf": 0.22,
                "validation.iou": 0.57,
                "validation.plots": False,
                "validation.save_json": False,
                "validation.workers": 3,
            }
            return mapping.get(key, default)

    monkeypatch.setattr(validate_helpers_module, "GUIConfigManager", lambda: _DummyConfig())

    thread = validate_helpers_module._ValidateThread(
        model_path="weights/demo.pt",
        data_config="data/demo.yaml",
    )

    assert thread.imgsz == 704
    assert thread.batch == 5
    assert thread.device == "cpu"
    assert thread.conf == 0.22
    assert thread.iou == 0.57
    assert thread.plots is False
    assert thread.save_json is False
    assert thread.workers == 3


def test_validate_thread_reports_prestart_cancellation_separately():
    thread = validate_helpers_module._ValidateThread(
        model_path="weights/demo.pt",
        data_config="data/demo.yaml",
    )
    cancelled = []
    errors = []
    thread.cancelled.connect(lambda: cancelled.append(True))
    thread.error_occurred.connect(errors.append)

    thread.request_stop()
    thread.run()

    assert cancelled == [True]
    assert errors == []


def test_validate_thread_cancels_modern_validation_at_batch_boundary(monkeypatch):
    callbacks = {}

    class _FakeModel:
        def add_callback(self, event_name, callback):
            callbacks[event_name] = callback

        def val(self, **_kwargs):
            thread.request_stop()
            callbacks["on_val_batch_start"](self)
            raise AssertionError("cancel callback must stop validation")

    profile = SimpleNamespace(
        supports_val=True,
        task_type="detect",
        task_label="目标检测",
        family="yolov8",
        version="YOLOv8",
        loader_name="YOLO",
    )
    monkeypatch.setattr(validate_helpers_module, "infer_model_family", lambda _path: "yolov8")
    monkeypatch.setattr(validate_helpers_module, "infer_model_task_type", lambda _path: "detect")
    monkeypatch.setattr(
        validate_helpers_module,
        "load_yolo_family_model",
        lambda _path: (_FakeModel(), profile),
    )
    thread = validate_helpers_module._ValidateThread(
        model_path="weights/demo.pt",
        data_config="data/demo.yaml",
    )
    cancelled = []
    results = []
    errors = []
    thread.cancelled.connect(lambda: cancelled.append(True))
    thread.result_ready.connect(results.append)
    thread.error_occurred.connect(errors.append)

    thread.run()

    assert cancelled == [True]
    assert results == []
    assert errors == []


def test_validate_page_start_lets_thread_resolve_config_imgsz(qtbot, monkeypatch):
    class _DummyThread:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.progress_changed = SimpleNamespace(connect=lambda *_args, **_kwargs: None)
            self.result_ready = SimpleNamespace(connect=lambda *_args, **_kwargs: None)
            self.cancelled = SimpleNamespace(connect=lambda *_args, **_kwargs: None)
            self.error_occurred = SimpleNamespace(connect=lambda *_args, **_kwargs: None)
            self.finished = SimpleNamespace(connect=lambda *_args, **_kwargs: None)

        def isRunning(self):
            return False

        def start(self):
            captured["started"] = True

    captured = {}
    monkeypatch.setattr(validate_page_module, "_ValidateThread", _DummyThread)
    monkeypatch.setattr(
        validate_page_module,
        "check_training_resource_guard",
        lambda: SimpleNamespace(allowed=True, issues=[]),
    )
    monkeypatch.setattr(
        validate_page_module.ToastNotification,
        "show_message",
        staticmethod(lambda *args, **kwargs: None),
    )

    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    page._model_path = "weights/demo.pt"
    page._data_path = "data/demo.yaml"

    page._on_start()

    assert captured["model_path"] == "weights/demo.pt"
    assert captured["data_config"] == "data/demo.yaml"
    assert "imgsz" not in captured
    assert captured["started"] is True


def test_validate_page_running_validation_button_requests_stop(qtbot):
    class _Worker:
        requested = False

        @staticmethod
        def isRunning():
            return True

        def request_stop(self):
            self.requested = True

    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    worker = _Worker()
    page._thread = worker

    page._on_start()

    assert worker.requested is True
    assert page._btn_val.isEnabled() is False
    assert page._btn_val.text() == "正在停止..."
    assert "当前验证批次" in page._progress_msg.text()


def test_validate_page_support_matrix_visible(qtbot, monkeypatch):
    monkeypatch.setattr(
        validate_page_module,
        "build_yolo_support_matrix",
        lambda config=None: [
            _SupportProfileStub(
                "YOLO26",
                "目标检测",
                {"train", "validate", "predict", "track", "export", "report", "leaderboard", "ab_test", "release"},
            ),
            _SupportProfileStub(
                "YOLO-NAS",
                "目标检测",
                {"train", "validate", "report", "leaderboard"},
                reason="当前运行时尚未接入统一推理/导出入口。",
            ),
        ],
    )

    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)

    assert page._support_table.rowCount() == 2
    assert page._support_table.columnCount() == 12
    assert page._support_table.item(0, 0).text() == "YOLO26"
    assert page._support_table.item(0, 2).text() == "支持"
    assert page._support_table.item(1, 4).text() == "灰置"
    assert "2 个家族/任务条目" in page._support_summary_lbl.text()


def test_validate_page_support_matrix_uses_theme_selection_for_current_profile(qtbot, monkeypatch):
    profiles = [
        _SupportProfileStub(
            "YOLO26",
            "detect",
            {"train", "validate", "predict"},
            family="yolo26",
            task_type="detect",
        ),
        _SupportProfileStub(
            "YOLOv8",
            "detect",
            {"train", "validate", "predict"},
            family="yolov8",
            task_type="detect",
        ),
    ]
    monkeypatch.setattr(
        validate_page_module,
        "build_yolo_support_matrix",
        lambda config=None: profiles,
    )
    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    page._capability_profile = profiles[1]

    page._refresh_support_panel()

    assert [index.row() for index in page._support_table.selectionModel().selectedRows()] == [1]
    assert all(
        page._support_table.item(1, column).background().style() == Qt.BrushStyle.NoBrush
        for column in range(page._support_table.columnCount())
    )


def test_validate_page_scrolls_to_read_support_matrix_on_compact_viewport(qtbot):
    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    page.resize(900, 600)
    page.show()
    qtbot.waitExposed(page)

    scroll_bar = page._content_scroll.verticalScrollBar()
    assert scroll_bar.maximum() > 0
    assert page._support_table.minimumHeight() == 220

    page._content_scroll.ensureWidgetVisible(page._support_table)
    qtbot.waitUntil(lambda: scroll_bar.value() > 0)

    assert page._support_table.viewport().height() >= page._support_table.rowHeight(0)


def test_validate_page_can_switch_to_recent_trained_model(qtbot, monkeypatch):
    class _DummyConfig:
        def get(self, key: str, default=None):
            if key == "paths.data_config":
                return ""
            return default

        def get_model_path(self, default: str = "yolov8/weights/yolov8n.pt") -> str:
            return default

    notifications = []
    monkeypatch.setattr(validate_page_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(
        validate_page_module,
        "find_preferred_trained_model",
        lambda _cfg: "yolov8/weights/shape3_best.pt",
    )
    monkeypatch.setattr(
        validate_page_module.ToastNotification,
        "show_message",
        staticmethod(
            lambda message, level="INFO", **_kwargs: notifications.append((message, level))
        ),
    )

    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)

    assert page._model_path_lbl.text() == "shape3_best.pt"
    page._apply_model_path("custom/manual.pt")

    page._on_use_trained_model()

    assert page._model_path == "yolov8/weights/shape3_best.pt"
    assert page._model_path_lbl.text() == "shape3_best.pt"
    assert notifications[-1] == ("已切换到最近训练模型：shape3_best.pt", "OK")


def test_validate_page_recovers_from_missing_config_default(qtbot, monkeypatch, tmp_path):
    weights_dir = tmp_path / "yolov8" / "weights"
    weights_dir.mkdir(parents=True)
    (weights_dir / "manual_custom.pt").write_bytes(b"manual")

    class _DummyConfig:
        def get(self, key: str, default=None):
            if key in {"paths.data_config", "training.model_path"}:
                return ""
            return default

        def get_model_path(self, default: str = "yolov8/weights/yolov8n.pt") -> str:
            return "yolov8/weights/missing_default.pt"

    class _PathHelper:
        project_root = tmp_path

    monkeypatch.setattr(validate_page_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(path_module, "get_path_helper", lambda: _PathHelper())

    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)

    assert page._model_path == "yolov8/weights/manual_custom.pt"
    assert page._model_path_lbl.text() == "manual_custom.pt"


def test_validate_page_can_switch_to_recommended_model(qtbot, monkeypatch):
    class _DummyConfig:
        def __init__(self):
            self.model_path = ""
            self.saved = False

        def get(self, key: str, default=None):
            if key == "paths.data_config":
                return "data/factory.yaml"
            return default

        def get_model_path(self, default: str = "yolov8/weights/yolov8n.pt") -> str:
            return default

        def set_model_path(self, model_path: str):
            self.model_path = model_path

        def save(self):
            self.saved = True

    config = _DummyConfig()
    notifications = []
    calls = []
    recommendation = SimpleNamespace(
        record=SimpleNamespace(
            relative_path="yolov8/weights/factory_best.pt",
            name="factory_best.pt",
        ),
        reasons=["和当前数据集有直接验证记录", "最近 7 天内验证过"],
    )
    monkeypatch.setattr(validate_page_module, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(validate_page_module, "find_preferred_trained_model", lambda _cfg: "")
    monkeypatch.setattr(
        validate_page_module,
        "recommend_model_for_dataset",
        lambda dataset_path, task_type, config=None: calls.append((dataset_path, task_type, config)) or recommendation,
    )
    monkeypatch.setattr(
        validate_page_module.ToastNotification,
        "show_message",
        staticmethod(
            lambda message, level="INFO", **_kwargs: notifications.append((message, level))
        ),
    )

    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)

    page._on_use_recommended_model()

    assert calls == [("data/factory.yaml", "detect", config)]
    assert config.model_path == "yolov8/weights/factory_best.pt"
    assert config.saved is True
    assert page._model_path == "yolov8/weights/factory_best.pt"
    assert page._model_path_lbl.text() == "factory_best.pt"
    assert notifications[-1][1] == "OK"
    assert "已切换到推荐模型并设为推理默认" in notifications[-1][0]


def test_validate_page_records_result_to_model_library(qtbot, monkeypatch):
    class _DummyConfig:
        def get(self, key: str, default=None):
            if key == "paths.data_config":
                return "data/test.yaml"
            return default

        def get_model_path(self, default: str = "yolov8/weights/yolov8n.pt") -> str:
            return "yolov8/weights/custom_best.pt"

    saved = []
    reports = []
    notifications = []
    monkeypatch.setattr(validate_page_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(validate_page_module, "find_preferred_trained_model", lambda _cfg: "")
    monkeypatch.setattr(
        validate_page_module,
        "resolve_available_model_path",
        lambda cfg: cfg.get_model_path(),
    )
    monkeypatch.setattr(
        validate_page_module,
        "record_model_validation_result",
        lambda model_path, data_path, result: saved.append((model_path, data_path, result)),
    )
    monkeypatch.setattr(
        validate_page_module,
        "generate_validation_report_bundle",
        lambda model_path, data_path, result: reports.append((model_path, data_path, result))
        or type("Bundle", (), {"output_dir": "runs/reports/validation"})(),
    )
    monkeypatch.setattr(
        validate_page_module.ToastNotification,
        "show_message",
        staticmethod(
            lambda message, level="INFO", **_kwargs: notifications.append((message, level))
        ),
    )

    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)

    result = {"mAP50": 0.88, "mAP50-95": 0.61, "Precision": 0.82, "Recall": 0.79}
    page._on_result(result)

    assert saved == [("yolov8/weights/custom_best.pt", "data/test.yaml", result)]
    assert reports == [("yolov8/weights/custom_best.pt", "data/test.yaml", result)]
    assert page._result_labels["mAP50"].text() == "0.8800"
    assert notifications[-1] == (
        "目标检测验证完成 mAP50=0.8800 / Precision=0.8200 / Recall=0.7900，已记录到模型库排行榜并生成中文报告",
        "OK",
    )


def test_validate_page_error_feedback_uses_configured_preview_and_toast_duration(qtbot, monkeypatch):
    defaults = {
        "validate_page.progress_error_preview_max_chars": 6,
        "validate_page.toast_error_message_max_chars": 4,
        "validate_page.toast_error_duration_ms": 1400,
    }
    monkeypatch.setattr(
        validate_page_run_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        validate_page_run_module.ToastNotification,
        "show_message",
        staticmethod(
            lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
                (message, level, duration_ms)
            )
        ),
    )

    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)

    page._on_error("abcdefghij")

    assert page._progress_msg.text().endswith("abcdef...")
    assert notifications[-1][0].endswith("abcd...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400


def test_validate_page_warning_feedback_previews_exception_and_uses_duration(qtbot, monkeypatch):
    defaults = {
        "validate_page.progress_error_preview_max_chars": 6,
        "validate_page.toast_error_message_max_chars": 4,
        "validate_page.toast_warning_duration_ms": 1300,
    }
    monkeypatch.setattr(
        validate_page_run_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    monkeypatch.setattr(
        validate_page_module,
        "record_model_validation_result",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("abcdefghij")),
    )
    notifications = []
    monkeypatch.setattr(
        validate_page_run_module.ToastNotification,
        "show_message",
        staticmethod(
            lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
                (message, level, duration_ms)
            )
        ),
    )

    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    page._model_path = "yolov8/weights/custom_best.pt"
    page._data_path = "data/test.yaml"

    page._on_result({"mAP50": 0.88, "Precision": 0.82, "Recall": 0.79})

    assert notifications[-1][0].endswith("abcd...")
    assert notifications[-1][1] == "WARN"
    assert notifications[-1][2] == 1300


def test_validate_page_has_no_inline_error_preview_slices():
    source = Path(validate_page_run_module.__file__).read_text(encoding="utf-8")

    assert "msg[:80]" not in source
    assert "msg[:40]" not in source
    assert "：{exc}" not in source


def test_validate_page_classification_result_uses_dynamic_metric_cards(qtbot, monkeypatch):
    monkeypatch.setattr(
        validate_page_module,
        "record_model_validation_result",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        validate_page_module,
        "generate_validation_report_bundle",
        lambda *args, **kwargs: type("Bundle", (), {"json_path": ""})(),
    )
    monkeypatch.setattr(
        validate_page_module.ToastNotification,
        "show_message",
        staticmethod(lambda *args, **kwargs: None),
    )
    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)

    page._on_result(
        {
            "task_type": "classify",
            "Top1": 0.91,
            "Top5": 0.98,
            "mAP50": 0.91,
            "mAP50-95": 0.98,
            "Precision": 0.91,
            "Recall": 0.98,
            "display_metrics": [
                ("Top1", 0.91),
                ("Top5", 0.98),
                ("备用指标1", None),
                ("备用指标2", None),
            ],
        }
    )

    assert page._result_caption_labels["mAP50"].text() == "Top1"
    assert page._result_caption_labels["mAP50-95"].text() == "Top5"
    assert page._result_labels["mAP50"].text() == "0.9100"
    assert page._result_labels["Precision"].text() == "—"


def test_validate_page_resource_guard_blocks_start(qtbot, monkeypatch):
    class _DummyConfig:
        def get(self, key: str, default=None):
            if key == "paths.data_config":
                return "data/test.yaml"
            return default

        def get_model_path(self, default: str = "yolov8/weights/yolov8n.pt") -> str:
            return "yolov8/weights/custom_best.pt"

    notifications = []
    monkeypatch.setattr(validate_page_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(validate_page_module, "find_preferred_trained_model", lambda _cfg: "")
    monkeypatch.setattr(
        validate_page_module,
        "check_training_resource_guard",
        lambda: SimpleNamespace(allowed=False, issues=["磁盘空间不足"]),
    )
    monkeypatch.setattr(
        validate_page_module.ToastNotification,
        "show_message",
        staticmethod(
            lambda message, level="INFO", **_kwargs: notifications.append((message, level))
        ),
    )

    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)

    page._on_start()

    assert page._thread is None
    assert notifications[-1][1] == "WARN"
    assert "资源保护器已延后本次验证" in notifications[-1][0]


def test_validate_page_classification_dataset_uses_directory_picker(qtbot, monkeypatch, tmp_path):
    class_dir = tmp_path / "classify_dataset"
    class_dir.mkdir()

    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)
    page._apply_model_path("yolov8/weights/yolov8n-cls.pt")

    monkeypatch.setattr(
        validate_page_module.QFileDialog,
        "getExistingDirectory",
        staticmethod(lambda *args, **kwargs: str(class_dir)),
    )

    page._on_choose_data()

    assert page._data_path == str(class_dir)
    assert page._data_path_lbl.text() == "classify_dataset"


def test_validate_thread_supports_legacy_classification_bridge(monkeypatch):
    class _DummyConfig:
        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov5.root":
                return "D:/legacy/yolov5"
            return default

    runtime = LegacyRuntimeInfo(
        family="yolov5",
        display_name="YOLOv5",
        root_dir="D:/legacy/yolov5",
        train_script="classify/train.py",
        val_script="classify/val.py",
        available=True,
    )
    payloads = []
    monkeypatch.setattr(validate_helpers_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(validate_helpers_module, "discover_legacy_runtime", lambda *args, **kwargs: runtime)
    monkeypatch.setattr(validate_helpers_module, "legacy_task_bridge_ready", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        validate_helpers_module,
        "run_legacy_validation",
        lambda *args, **kwargs: LegacyValResult(
            metrics={"Top1": 0.93, "Top5": 0.99, "Accuracy": 0.93},
            stdout="",
            command=[],
        ),
    )

    thread = validate_helpers_module._ValidateThread("weights/yolov5n-cls.pt", "data/classify")
    thread.result_ready.connect(payloads.append)
    thread.run()

    assert payloads
    assert payloads[0]["task_type"] == "classify"
    assert payloads[0]["primary_metric_label"] == "Top1"
    assert payloads[0]["model_loader"] == "LegacyRuntimeBridge"
