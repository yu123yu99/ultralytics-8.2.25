from types import SimpleNamespace

from yolov8.gui.widgets import quantize_page as quantize_page_module


def test_quantize_page_uses_extracted_helpers_and_sections(qtbot):
    page = quantize_page_module.QuantizePage()
    qtbot.addWidget(page)

    assert page is not None
    assert quantize_page_module._QuantizeThread.__module__.endswith(
        "quantize_page_helpers"
    )
    assert page._build_ui.__module__.endswith("quantize_page_sections")
    assert page._build_controls_panel.__module__.endswith(
        "quantize_page_sections"
    )
    assert page._build_result_panel.__module__.endswith(
        "quantize_page_sections"
    )
    assert page._btn.text() == "开始量化"


def test_quantize_page_result_updates_labels(qtbot, monkeypatch, tmp_path):
    page = quantize_page_module.QuantizePage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        quantize_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    out_file = tmp_path / "model-int8.engine"
    out_file.write_bytes(b"1234567890")

    page._on_result(str(out_file))

    assert page._out_path_lbl.text() == str(out_file)
    assert page._btn_open.isEnabled() is True
    assert "文件大小:" in page._size_lbl.text()
    assert notifications[-1][1] == "OK"


def test_quantize_page_open_dir_without_result_reports_warning(qtbot, monkeypatch):
    page = quantize_page_module.QuantizePage()
    qtbot.addWidget(page)

    notifications = []
    monkeypatch.setattr(
        quantize_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page._out_path = ""
    page._on_open_dir()

    assert page._status_lbl.objectName() == "StatusWarningLabel"
    assert "暂无可打开的量化结果" in page._status_lbl.text()
    assert notifications[-1][1] == "WARN"


def test_quantize_page_open_dir_failure_reports_error(qtbot, monkeypatch, tmp_path):
    page = quantize_page_module.QuantizePage()
    qtbot.addWidget(page)

    out_file = tmp_path / "model-int8.engine"
    out_file.write_bytes(b"artifact")
    page._out_path = str(out_file)

    notifications = []
    monkeypatch.setattr(
        quantize_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    def _raise_open_error(*_args, **_kwargs):
        raise OSError("file manager denied")

    monkeypatch.setattr(quantize_page_module, "open_path", _raise_open_error)

    page._on_open_dir()

    assert page._status_lbl.objectName() == "StatusErrorLabel"
    assert "打开量化结果目录失败" in page._status_lbl.text()
    assert "file manager denied" in page._status_lbl.text()
    assert notifications[-1][1] == "ERROR"


def test_quantize_page_exposes_only_verified_backends(qtbot):
    page = quantize_page_module.QuantizePage()
    qtbot.addWidget(page)

    modes = {
        page._type_combo.itemData(index)
        for index in range(page._type_combo.count())
    }
    assert modes == {"int8", "fp16"}
    assert page._type_combo.currentData() == "int8"
    assert page._btn_cal.isEnabled() is True

    page._on_type_changed("fp16")
    assert page._btn_cal.isEnabled() is False
    page._on_type_changed("int8")
    assert page._btn_cal.isEnabled() is True


def test_quantize_page_chooses_model_and_calibration_paths(
    qtbot,
    monkeypatch,
    tmp_path,
):
    page = quantize_page_module.QuantizePage()
    qtbot.addWidget(page)
    model_path = tmp_path / "model.pt"
    data_path = tmp_path / "data.yaml"
    responses = iter(
        [
            (str(model_path), "weights"),
            (str(data_path), "yaml"),
            ("", ""),
        ]
    )
    calls = []

    def choose(*args):
        calls.append(args)
        return next(responses)

    monkeypatch.setattr(
        quantize_page_module.QFileDialog,
        "getOpenFileName",
        choose,
    )

    page._on_choose()
    page._on_choose_cal()
    page._on_choose_cal()

    assert page._model_path == str(model_path)
    assert page._cal_data_path == str(data_path)
    assert calls[0][2] == page._model_dialog_initial_dir
    assert calls[1][2] == page._calibration_dialog_initial_dir


def test_quantize_page_resolves_default_model_and_reports_failure(
    qtbot,
    monkeypatch,
    tmp_path,
):
    page = quantize_page_module.QuantizePage()
    qtbot.addWidget(page)
    model_path = tmp_path / "model.pt"
    helper = SimpleNamespace(_resolve_path=lambda _path: model_path)
    monkeypatch.setattr(
        "yolov8.utils.common.path.get_path_helper",
        lambda: helper,
    )
    monkeypatch.setattr(page._config, "get_model_path", lambda: "model.pt")

    assert page._resolve_default_model_path() is True
    assert page._model_path == str(model_path)

    notifications = []
    monkeypatch.setattr(
        page._config,
        "get_model_path",
        lambda: (_ for _ in ()).throw(RuntimeError("missing config")),
    )
    monkeypatch.setattr(
        quantize_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )
    assert page._resolve_default_model_path() is False
    assert notifications[-1][1] == "WARN"


def test_quantize_page_run_forwards_calibration_and_signals(
    qtbot,
    monkeypatch,
    tmp_path,
):
    page = quantize_page_module.QuantizePage()
    qtbot.addWidget(page)
    source = tmp_path / "model.pt"
    source.write_bytes(b"model")
    page._model_path = str(source)
    page._cal_data_path = str(tmp_path / "data.yaml")
    captured = {}

    class Hook:
        def __init__(self):
            self.callbacks = []

        def connect(self, callback):
            self.callbacks.append(callback)

        def emit(self, *args):
            for callback in self.callbacks:
                callback(*args)

    class Thread:
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            self.progress_changed = Hook()
            self.result_ready = Hook()
            self.error_occurred = Hook()
            self.finished = Hook()
            self.started = False

        def isRunning(self):
            return False

        def start(self):
            self.started = True

    notifications = []
    monkeypatch.setattr(quantize_page_module, "_QuantizeThread", Thread)
    monkeypatch.setattr(
        quantize_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page._on_run()
    page._thread.progress_changed.emit(55, "running")
    page._thread.error_occurred.emit("failed")
    page._thread.finished.emit()

    assert captured["args"][:3] == (str(source), "int8", 640)
    assert captured["kwargs"]["calibration_data"] == page._cal_data_path
    assert page._progress.value() == 55
    assert page._status_lbl.text().startswith("[错误]")
    assert page._btn.isEnabled() is True
    assert page._btn.text() == "开始量化"
    assert notifications[0][1] == "INFO"
    assert notifications[-1][1] == "ERROR"


def test_quantize_page_run_short_circuits_active_or_missing_model(
    qtbot,
    monkeypatch,
):
    page = quantize_page_module.QuantizePage()
    qtbot.addWidget(page)
    page._thread = SimpleNamespace(isRunning=lambda: True)
    page._on_run()
    assert page._btn.isEnabled() is True

    page._thread = None
    monkeypatch.setattr(page, "_resolve_default_model_path", lambda: False)
    page._on_run()
    assert page._thread is None


def test_quantize_page_result_error_open_and_close_lifecycle(
    qtbot,
    monkeypatch,
    tmp_path,
):
    page = quantize_page_module.QuantizePage()
    qtbot.addWidget(page)
    notifications = []
    monkeypatch.setattr(
        quantize_page_module.ToastNotification,
        "show_message",
        lambda message, level="INFO": notifications.append((message, level)),
    )

    page._on_result(str(tmp_path / "missing.onnx"))
    assert page._btn_open.isEnabled() is True
    page._on_error("backend failed")
    page._on_finished()
    opened = []
    artifact = tmp_path / "model.onnx"
    artifact.write_bytes(b"onnx")
    page._out_path = str(artifact)
    monkeypatch.setattr(
        quantize_page_module,
        "open_path",
        lambda path, select: opened.append((path, select)),
    )
    page._on_open_dir()
    assert opened == [(artifact, True)]

    class Thread:
        def __init__(self, wait_result):
            self.wait_result = wait_result
            self.interrupted = False

        def isRunning(self):
            return True

        def requestInterruption(self):
            self.interrupted = True

        def wait(self, timeout):
            assert timeout == page._shutdown_timeout_ms
            return self.wait_result

    class Event:
        def __init__(self):
            self.accepted = False
            self.ignored = False

        def accept(self):
            self.accepted = True

        def ignore(self):
            self.ignored = True

    page._thread = Thread(False)
    blocked = Event()
    page.closeEvent(blocked)
    assert page._thread.interrupted is True
    assert blocked.ignored is True

    page._thread = Thread(True)
    accepted = Event()
    page.closeEvent(accepted)
    assert accepted.accepted is True
