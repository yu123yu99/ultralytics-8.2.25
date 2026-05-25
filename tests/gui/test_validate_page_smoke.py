from types import SimpleNamespace

from yolov8.gui.widgets import validate_page as validate_page_module
from yolov8.gui.widgets import validate_page_helpers as validate_helpers_module
from yolov8.utils.yolo_legacy_runtime import LegacyRuntimeInfo, LegacyValResult


class _SupportProfileStub:
    def __init__(self, version: str, task_label: str, enabled: set[str], reason: str = "", notes=None):
        self.version = version
        self.task_label = task_label
        self._enabled = set(enabled)
        self._reason = reason
        self.notes = list(notes or [])

    def capability_enabled(self, capability: str) -> bool:
        return capability in self._enabled

    def capability_reason(self, capability: str) -> str:
        return "" if capability in self._enabled else self._reason


def test_validate_page_uses_extracted_helpers_and_sections(qtbot):
    page = validate_page_module.ValidatePage()
    qtbot.addWidget(page)

    assert page is not None
    assert validate_page_module._ValidateThread.__module__.endswith(
        "validate_page_helpers"
    )
    assert validate_page_module._MisDetectExportThread.__module__.endswith(
        "validate_page_helpers"
    )
    assert page._build_ui.__module__.endswith("validate_page_sections")
    assert page._create_report_center_dialog.__module__.endswith(
        "validate_page_sections"
    )
    assert page._btn_val.text() == "开始验证"
    assert "mAP50" in page._result_labels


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


def test_validate_page_start_lets_thread_resolve_config_imgsz(qtbot, monkeypatch):
    class _DummyThread:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.progress_changed = SimpleNamespace(connect=lambda *_args, **_kwargs: None)
            self.result_ready = SimpleNamespace(connect=lambda *_args, **_kwargs: None)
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
