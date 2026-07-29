from pathlib import Path
from types import SimpleNamespace

from PySide6.QtGui import QColor
from PySide6.QtCore import Qt

from yolov8.gui.utils.qss_loader import load_stylesheet
from yolov8.gui.widgets import export_page as export_page_module


def _dark_pixel_ratio(widget, *, threshold: float = 120.0) -> float:
    image = widget.grab().toImage()
    width = image.width()
    height = image.height()
    if width <= 0 or height <= 0:
        return 1.0

    dark_pixels = 0
    for y in range(height):
        for x in range(width):
            color = QColor(image.pixel(x, y))
            luminance = (
                color.red() * 0.2126
                + color.green() * 0.7152
                + color.blue() * 0.0722
            )
            if luminance < threshold:
                dark_pixels += 1
    return dark_pixels / (width * height)


def test_export_page_uses_extracted_helpers_and_sections(qtbot):
    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    assert page is not None
    assert export_page_module._ExportThread.__module__.endswith("export_page_helpers")
    assert page._build_ui.__module__.endswith("export_page_sections")


def test_export_page_support_matrix_visible(qtbot):
    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    assert page._support_table.rowCount() > 0
    assert "导出链" in page._support_summary_lbl.text()


def test_export_page_support_matrix_uses_light_theme_surfaces(qtbot, qapp):
    previous_style = qapp.styleSheet()
    try:
        qapp.setStyleSheet(load_stylesheet("command_center_light"))
        page = export_page_module.ExportPage()
        qtbot.addWidget(page)
        page.resize(1280, 820)
        page.show()
        qtbot.wait(50)
        qapp.processEvents()

        assert _dark_pixel_ratio(page._support_table.viewport()) < 0.08
    finally:
        qapp.setStyleSheet(previous_style)


def test_export_page_result_updates_labels(qtbot, monkeypatch, tmp_path):
    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        export_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
    )

    out_file = tmp_path / "demo.onnx"
    out_file.write_bytes(b"1234567890")

    page._on_result(str(out_file))

    assert page._result_path_lbl.text() == str(out_file)
    assert page._btn_open.isEnabled() is True
    assert "MB" in page._result_size_lbl.text()
    assert notifications[-1][1] == "OK"


def test_export_page_reports_recursive_directory_artifact_size(qtbot, tmp_path):
    page = export_page_module.ExportPage()
    qtbot.addWidget(page)
    artifact = tmp_path / "model_openvino_model"
    artifact.mkdir()
    (artifact / "model.xml").write_bytes(b"x" * (1024 * 1024))
    (artifact / "model.bin").write_bytes(b"x" * (512 * 1024))

    page._set_exported_artifact(str(artifact))

    assert page._result_path_lbl.text() == str(artifact)
    assert page._result_size_lbl.text() == "产物大小: 1.50 MB"
    assert page._btn_open.isEnabled() is True


def test_export_page_feedback_uses_configured_preview_and_toast_duration(qtbot, monkeypatch):
    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    defaults = {
        "export_page.status_error_preview_max_chars": 6,
        "export_page.toast_error_message_max_chars": 4,
        "export_page.toast_error_duration_ms": 1400,
        "export_page.toast_success_duration_ms": 1200,
    }
    monkeypatch.setattr(
        export_page_module,
        "get_gui_int_default",
        lambda key: defaults[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        export_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    page._on_error("abcdefghij")

    assert page._status_lbl.text().endswith("abcdef...")
    assert notifications[-1][0].endswith("abcd...")
    assert notifications[-1][1] == "ERROR"
    assert notifications[-1][2] == 1400


def test_export_page_success_toast_uses_configured_duration(qtbot, monkeypatch, tmp_path):
    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    monkeypatch.setattr(
        export_page_module,
        "get_gui_int_default",
        lambda key: {"export_page.toast_success_duration_ms": 1200}[key],
        raising=False,
    )
    notifications = []
    monkeypatch.setattr(
        export_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", duration_ms=None, **_kwargs: notifications.append(
            (message, level, duration_ms)
        ),
    )

    out_file = tmp_path / "demo.onnx"
    out_file.write_bytes(b"1234567890")

    page._on_result(str(out_file))

    assert notifications[-1][1] == "OK"
    assert notifications[-1][2] == 1200


def test_export_page_open_dir_without_result_reports_warning(qtbot, monkeypatch):
    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        export_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
    )

    page._exported_path = ""
    page._on_open_dir()

    assert page._result_status_lbl.objectName() == "StatusWarningLabel"
    assert "暂无可打开的导出结果" in page._result_status_lbl.text()
    assert notifications[-1][1] == "WARN"


def test_export_page_open_dir_failure_reports_error(qtbot, monkeypatch, tmp_path):
    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    out_file = tmp_path / "demo.onnx"
    out_file.write_bytes(b"artifact")
    page._exported_path = str(out_file)

    notifications = []
    monkeypatch.setattr(
        export_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: notifications.append((message, level)),
    )

    def _raise_open_error(*_args, **_kwargs):
        raise OSError("explorer denied")

    monkeypatch.setattr(export_page_module, "open_path", _raise_open_error)

    page._on_open_dir()

    assert page._result_status_lbl.objectName() == "StatusErrorLabel"
    assert "打开导出目录失败" in page._result_status_lbl.text()
    assert "explorer denied" in page._result_status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_export_page_has_no_inline_error_preview_slices():
    source = Path(export_page_module.__file__).read_text(encoding="utf-8")

    assert "msg[:80]" not in source
    assert "msg[:40]" not in source


def test_export_page_keeps_failure_summary_after_finished(qtbot, monkeypatch):
    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    monkeypatch.setattr(
        export_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO", **_kwargs: None,
    )

    page._on_error("ONNX Runtime NOT FOUND. Install with: pip install onnxruntime")
    page._on_finished()

    assert "ONNX Runtime NOT FOUND" in page._result_status_lbl.text()
    assert "pip install onnxruntime" in page._result_status_lbl.text()
    assert page._result_status_lbl.objectName() == "StatusErrorLabel"
    assert page._btn_export.isEnabled() is True


def test_export_thread_rejects_missing_backend_artifact(monkeypatch, tmp_path):
    missing_export = tmp_path / "missing.onnx"
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"weights")

    from yolov8.gui.widgets.export_subprocess_protocol import (
        encode_export_protocol_line,
    )
    from yolov8.utils.common.streaming_subprocess import StreamingSubprocessResult

    def fake_runner(_command, *, on_line, **_kwargs):
        on_line(
            encode_export_protocol_line(
                "result",
                {
                    "staged_path": str(missing_export),
                    "destination_name": missing_export.name,
                },
            )
        )
        return StreamingSubprocessResult(returncode=0, output="")

    monkeypatch.setattr(
        "yolov8.gui.widgets.export_page_helpers.run_streaming_subprocess",
        fake_runner,
    )

    thread = export_page_module._ExportThread(
        model_path=str(model_path),
        fmt="onnx",
        imgsz=320,
        half=False,
    )
    results = []
    errors = []
    thread.result_ready.connect(results.append)
    thread.error_occurred.connect(errors.append)

    thread.run()

    assert results == []
    assert errors
    assert "missing.onnx" in errors[0]


def test_export_thread_cancellation_retains_completed_artifact(monkeypatch, tmp_path):
    export_path = tmp_path / "model.onnx"
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"weights")

    thread = export_page_module._ExportThread(
        model_path=str(model_path),
        fmt="onnx",
        imgsz=320,
        half=False,
    )

    from yolov8.gui.widgets.export_subprocess_protocol import (
        encode_export_protocol_line,
    )
    from yolov8.utils.common.streaming_subprocess import StreamingSubprocessCancelled

    def fake_runner(command, *, on_line, **_kwargs):
        payload_path = Path(command[-1])
        staged_path = payload_path.parent / export_path.name
        staged_path.write_bytes(b"onnx")
        on_line(
            encode_export_protocol_line(
                "result",
                {
                    "staged_path": str(staged_path),
                    "destination_name": export_path.name,
                },
            )
        )
        thread.request_stop()
        raise StreamingSubprocessCancelled("cancelled after completed marker")

    monkeypatch.setattr(
        "yolov8.gui.widgets.export_page_helpers.run_streaming_subprocess",
        fake_runner,
    )
    results = []
    cancelled = []
    errors = []
    thread.result_ready.connect(results.append)
    thread.cancelled.connect(cancelled.append)
    thread.error_occurred.connect(errors.append)

    thread.run()

    assert results == []
    assert cancelled == [str(export_path)]
    assert errors == []


def test_export_page_shutdown_requests_stop_and_releases_thread(qtbot):
    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    class _FakeThread:
        def __init__(self):
            self.running = True
            self.stop_requested = False
            self.deleted = False

        def isRunning(self):
            return self.running

        def request_stop(self):
            self.stop_requested = True

        def wait(self, _timeout_ms):
            self.running = False
            return True

        def deleteLater(self):
            self.deleted = True

    thread = _FakeThread()
    page._thread = thread

    assert page.shutdown_background_tasks(timeout_ms=100) is True
    assert thread.stop_requested is True
    assert thread.deleted is True
    assert page._thread is None


def test_export_thread_validates_tensorrt_engine_before_success(monkeypatch, tmp_path):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"weights")
    request_dir = tmp_path / "request"
    request_dir.mkdir()

    from yolov8.gui.widgets import export_runtime

    class _FakeModel:
        def export(self, **_kwargs):
            engine_path = request_dir / "model.engine"
            engine_path.write_bytes(b"engine")
            return str(engine_path)

    monkeypatch.setattr(
        export_runtime,
        "_load_export_model",
        lambda *_args: (_FakeModel(), False),
    )
    monkeypatch.setattr(
        export_runtime,
        "canonicalize_runtime_device_key",
        lambda _device: "cpu",
    )
    monkeypatch.setattr(
        export_runtime,
        "GUIConfigManager",
        lambda: object(),
    )
    monkeypatch.setattr(
        export_runtime,
        "load_tensorrt_validation_settings",
        lambda _config: object(),
    )
    calls = []
    monkeypatch.setattr(
        export_runtime,
        "validate_tensorrt_engine",
        lambda path, settings: calls.append((path, settings))
        or SimpleNamespace(input_count=1, output_count=1),
    )

    request = export_runtime.ExportJobRequest(
        model_path=model_path,
        request_dir=request_dir,
        export_format="engine",
        imgsz=32,
        half=False,
        device="cpu",
    )
    progress = []
    artifact = export_runtime.execute_staged_export(
        request,
        progress=lambda value, message: progress.append((value, message)),
    )

    assert calls and calls[0][0] == artifact.path
    assert any(value == 85 and "TensorRT" in message for value, message in progress)
    assert artifact.path.is_file()


def test_export_page_disables_button_for_sam_model(qtbot, monkeypatch):
    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "yolov8/weights/mobile_sam.pt"

    monkeypatch.setattr(export_page_module, "GUIConfigManager", lambda: _DummyConfig())

    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    assert page._btn_export.isEnabled() is False
    assert "导出" in page._btn_export.toolTip()


def test_export_page_switches_legacy_classify_export_state_by_format(qtbot, monkeypatch, tmp_path):
    runtime_dir = tmp_path / "yolov5"
    (runtime_dir / "classify").mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "val.py").write_text("print('val')\n", encoding="utf-8")
    (runtime_dir / "export.py").write_text("print('export')\n", encoding="utf-8")
    (runtime_dir / "classify" / "train.py").write_text("print('cls train')\n", encoding="utf-8")
    (runtime_dir / "classify" / "val.py").write_text("print('cls val')\n", encoding="utf-8")
    (runtime_dir / "classify" / "predict.py").write_text("print('cls predict')\n", encoding="utf-8")

    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "weights/yolov5n-cls.pt"

        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov5.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(export_page_module, "GUIConfigManager", lambda: _DummyConfig())

    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    assert page._fmt_combo.currentText().lower() == "onnx"
    assert page._btn_export.isEnabled() is True

    page._fmt_combo.setCurrentText("openvino")

    assert page._fmt_combo.currentText().lower() == "onnx"
    assert page._btn_export.isEnabled() is True
    assert page._btn_export.toolTip() == ""


def test_export_page_enables_button_for_external_yolox_runtime(qtbot, monkeypatch, tmp_path):
    runtime_dir = tmp_path / "yolox"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")
    (runtime_dir / "tools" / "demo.py").write_text("print('predict')\n", encoding="utf-8")
    (runtime_dir / "tools" / "export_onnx.py").write_text("print('export onnx')\n", encoding="utf-8")
    (runtime_dir / "tools" / "export_torchscript.py").write_text("print('export ts')\n", encoding="utf-8")

    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "weights/yolox_s.pth"

        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.yolox.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(export_page_module, "GUIConfigManager", lambda: _DummyConfig())

    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    assert page._btn_export.isEnabled() is True
    assert page._btn_export.toolTip() == ""


def test_export_page_switches_ppyoloe_export_state_by_format(qtbot, monkeypatch, tmp_path):
    runtime_dir = tmp_path / "ppyoloe"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "configs" / "ppyoloe").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")
    (runtime_dir / "tools" / "infer.py").write_text("print('infer')\n", encoding="utf-8")
    (runtime_dir / "tools" / "export_model.py").write_text("print('export')\n", encoding="utf-8")
    (runtime_dir / "configs" / "ppyoloe" / "ppyoloe_plus_crn_s_80e_coco.yml").write_text(
        "_BASE_: []\n",
        encoding="utf-8",
    )

    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "weights/ppyoloe_plus_crn_s_80e_coco.pdparams"

        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.ppyoloe.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(export_page_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(
        export_page_module,
        "ecosystem_export_bridge_ready",
        lambda *args, **kwargs: kwargs.get("export_format", "onnx") == "onnx",
    )
    monkeypatch.setattr(
        export_page_module,
        "build_ecosystem_export_reason",
        lambda *args, **kwargs: "" if kwargs.get("export_format", "onnx") == "onnx" else "仅支持导出 onnx",
    )

    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    assert page._fmt_combo.currentText().lower() == "onnx"
    assert page._btn_export.isEnabled() is True

    page._fmt_combo.setCurrentText("torchscript")

    assert page._btn_export.isEnabled() is False


def test_export_page_disables_ppyoloe_export_when_paddle2onnx_unavailable(qtbot, monkeypatch, tmp_path):
    runtime_dir = tmp_path / "ppyoloe"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "configs" / "ppyoloe").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")
    (runtime_dir / "tools" / "infer.py").write_text("print('infer')\n", encoding="utf-8")
    (runtime_dir / "tools" / "export_model.py").write_text("print('export')\n", encoding="utf-8")
    (runtime_dir / "configs" / "ppyoloe" / "ppyoloe_plus_crn_s_80e_coco.yml").write_text(
        "_BASE_: []\n",
        encoding="utf-8",
    )

    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "weights/ppyoloe_plus_crn_s_80e_coco.pdparams"

        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.ppyoloe.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(export_page_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(export_page_module, "ecosystem_export_bridge_ready", lambda *args, **kwargs: False)
    monkeypatch.setattr(
        export_page_module,
        "build_ecosystem_export_reason",
        lambda *args, **kwargs: "当前环境中的 paddle2onnx 动态库不可用",
    )

    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    assert page._btn_export.isEnabled() is False
    assert "paddle2onnx" in page._btn_export.toolTip()


def test_export_page_enables_ppyoloe_native_bundle_when_onnx_unavailable(qtbot, monkeypatch, tmp_path):
    runtime_dir = tmp_path / "ppyoloe"
    (runtime_dir / "tools").mkdir(parents=True)
    (runtime_dir / "configs" / "ppyoloe").mkdir(parents=True)
    (runtime_dir / "tools" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "tools" / "eval.py").write_text("print('eval')\n", encoding="utf-8")
    (runtime_dir / "tools" / "infer.py").write_text("print('infer')\n", encoding="utf-8")
    (runtime_dir / "tools" / "export_model.py").write_text("print('export')\n", encoding="utf-8")
    (runtime_dir / "configs" / "ppyoloe" / "ppyoloe_plus_crn_s_80e_coco.yml").write_text(
        "_BASE_: []\n",
        encoding="utf-8",
    )

    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "weights/ppyoloe_plus_crn_s_80e_coco.pdparams"

        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.ppyoloe.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(export_page_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(
        export_page_module,
        "ecosystem_export_bridge_ready",
        lambda *args, **kwargs: kwargs.get("export_format", "onnx") == "native_bundle",
    )
    monkeypatch.setattr(
        export_page_module,
        "build_ecosystem_export_reason",
        lambda *args, **kwargs: ""
        if kwargs.get("export_format", "onnx") == "native_bundle"
        else "当前环境中的 paddle2onnx 动态库不可用",
    )

    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    assert page._fmt_combo.currentText().lower() == "native_bundle"
    assert page._btn_export.isEnabled() is True


def test_export_page_enables_yolov4_native_bundle(qtbot, monkeypatch, tmp_path):
    runtime_dir = tmp_path / "yolov4"
    (runtime_dir / "cfg").mkdir(parents=True)
    (runtime_dir / "data").mkdir(parents=True)
    (runtime_dir / "darknet.exe").write_text("binary\n", encoding="utf-8")
    (runtime_dir / "cfg" / "yolov4.cfg").write_text("[net]\nwidth=416\nheight=416\n", encoding="utf-8")
    (runtime_dir / "data" / "coco.names").write_text("object\n", encoding="utf-8")

    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "weights/yolov4.weights"

        def get(self, key: str, default=None):
            if key == "ecosystem_runtime.yolov4.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(export_page_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(
        export_page_module,
        "ecosystem_export_bridge_ready",
        lambda *args, **kwargs: kwargs.get("export_format", "onnx") == "native_bundle",
    )
    monkeypatch.setattr(
        export_page_module,
        "build_ecosystem_export_reason",
        lambda *args, **kwargs: ""
        if kwargs.get("export_format", "onnx") == "native_bundle"
        else "当前仅支持导出 native_bundle 原生交付包",
    )

    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    assert page._fmt_combo.currentText().lower() == "native_bundle"
    assert page._btn_export.isEnabled() is True


def test_export_page_auto_switches_legacy_export_format_back_to_onnx(qtbot, monkeypatch, tmp_path):
    runtime_dir = tmp_path / "yolov5"
    (runtime_dir / "classify").mkdir(parents=True)
    (runtime_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    (runtime_dir / "val.py").write_text("print('val')\n", encoding="utf-8")
    (runtime_dir / "export.py").write_text("print('export')\n", encoding="utf-8")
    (runtime_dir / "classify" / "train.py").write_text("print('cls train')\n", encoding="utf-8")
    (runtime_dir / "classify" / "val.py").write_text("print('cls val')\n", encoding="utf-8")
    (runtime_dir / "classify" / "predict.py").write_text("print('cls predict')\n", encoding="utf-8")

    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "weights/yolov5n-cls.pt"

        def get(self, key: str, default=None):
            if key == "legacy_runtime.yolov5.root":
                return str(runtime_dir)
            return default

    monkeypatch.setattr(export_page_module, "GUIConfigManager", lambda: _DummyConfig())

    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    page._fmt_combo.setCurrentText("openvino")
    page._refresh_model_capability_state()

    assert page._fmt_combo.currentText().lower() == "onnx"
    assert page._btn_export.isEnabled() is True


def test_export_page_disables_openvino_when_runtime_missing(qtbot, monkeypatch):
    class _DummyConfig:
        def get_model_path(self, default="yolov8/weights/yolov8n.pt"):
            return "yolov8/weights/yolov8n.pt"

        def get(self, key: str, default=None):
            return default

    monkeypatch.setattr(export_page_module, "GUIConfigManager", lambda: _DummyConfig())
    monkeypatch.setattr(export_page_module, "is_openvino_available", lambda: False)
    monkeypatch.setattr(
        export_page_module,
        "build_openvino_unavailable_hint",
        lambda: "当前环境未安装 OpenVINO",
    )

    page = export_page_module.ExportPage()
    qtbot.addWidget(page)

    page._fmt_combo.setCurrentText("openvino")
    page._refresh_model_capability_state()

    assert page._fmt_combo.currentText().lower() == "openvino"
    assert page._btn_export.isEnabled() is False
    assert "OpenVINO" in page._btn_export.toolTip()

    openvino_index = page._fmt_combo.findText("openvino")
    openvino_item = page._fmt_combo.model().item(openvino_index)
    assert openvino_item.isEnabled() is False
    assert "OpenVINO" in openvino_item.toolTip()
    assert "OpenVINO" in openvino_item.data(Qt.ItemDataRole.ToolTipRole)
