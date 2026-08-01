from __future__ import annotations

import logging
import time
from pathlib import Path
from threading import Event

import yaml

from yolov8.gui.dialogs import pseudo_label_dialog as dialog_module


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


def _worker() -> dialog_module._PseudoLabelThread:
    return dialog_module._PseudoLabelThread(
        "teacher.pt",
        "images",
        "labels",
        0.75,
        400,
        5,
    )


def test_pseudo_label_worker_forwards_logs_and_removes_handler(
    monkeypatch,
) -> None:
    from yolov8.data import pseudo_labeler as pseudo_module

    closed: list[bool] = []

    class FakePseudoLabeler:
        def __init__(self, model_path: str) -> None:
            assert model_path == "teacher.pt"

        def generate_yolo_labels(self, **kwargs):
            assert callable(kwargs["should_cancel"])
            logging.getLogger(pseudo_module.__name__).info("sample complete")
            return {
                "success": 1,
                "empty_or_filtered": 2,
                "output_dir": "labels",
                "cancelled": False,
            }

        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(pseudo_module, "PseudoLabeler", FakePseudoLabeler)
    logger = logging.getLogger(pseudo_module.__name__)
    original_level = logger.level
    logger.setLevel(logging.INFO)
    handlers_before = tuple(logger.handlers)
    logs: list[str] = []
    results: list[dict] = []
    errors: list[str] = []
    worker = _worker()
    worker.log_msg.connect(logs.append)
    worker.result_ready.connect(results.append)
    worker.error_occurred.connect(errors.append)

    try:
        worker.run()
        assert logs == ["[INFO] sample complete"]
        assert results == [
            {
                "success": 1,
                "empty_or_filtered": 2,
                "output_dir": "labels",
                "cancelled": False,
            }
        ]
        assert errors == []
        assert closed == [True]
        assert tuple(logger.handlers) == handlers_before
        assert logger.level == logging.INFO
    finally:
        logger.setLevel(original_level)


def test_pseudo_label_worker_removes_handler_after_error(monkeypatch) -> None:
    from yolov8.data import pseudo_labeler as pseudo_module

    class FailingPseudoLabeler:
        def __init__(self, _model_path: str) -> None:
            pass

        def generate_yolo_labels(self, **_kwargs):
            raise RuntimeError("inference failed")

    monkeypatch.setattr(
        pseudo_module,
        "PseudoLabeler",
        FailingPseudoLabeler,
    )
    logger = logging.getLogger(pseudo_module.__name__)
    handlers_before = tuple(logger.handlers)
    errors: list[str] = []
    worker = _worker()
    worker.error_occurred.connect(errors.append)

    worker.run()

    assert errors == ["inference failed"]
    assert tuple(logger.handlers) == handlers_before


def test_pseudo_label_worker_reports_cancelled_result(monkeypatch) -> None:
    from yolov8.data import pseudo_labeler as pseudo_module

    class FakePseudoLabeler:
        def __init__(self, _model_path: str) -> None:
            pass

        def generate_yolo_labels(self, **kwargs):
            assert callable(kwargs["should_cancel"])
            return {
                "success": 0,
                "empty_or_filtered": 0,
                "output_dir": "labels",
                "cancelled": True,
            }

    monkeypatch.setattr(pseudo_module, "PseudoLabeler", FakePseudoLabeler)
    cancelled: list[dict] = []
    results: list[dict] = []
    errors: list[str] = []
    worker = _worker()
    worker.cancelled.connect(cancelled.append)
    worker.result_ready.connect(results.append)
    worker.error_occurred.connect(errors.append)

    worker.run()

    assert cancelled and cancelled[0]["cancelled"] is True
    assert results == []
    assert errors == []


def test_pseudo_label_dialog_uses_configured_defaults(qtbot) -> None:
    dialog = dialog_module.PseudoLabelDialog()
    qtbot.addWidget(dialog)

    assert dialog._conf_spn.value() == dialog.settings.pseudo_conf_threshold
    assert dialog._area_spn.value() == dialog.settings.min_box_area
    assert (
        dialog._margin_spn.value()
        == dialog.settings.pseudo_label_ignore_edge_margin
    )
    assert dialog.btn_run.isEnabled() is True
    assert dialog.btn_cancel.isEnabled() is False


def test_pseudo_label_dialog_real_thread_cancels_and_recovers(
    qtbot,
    monkeypatch,
    tmp_path,
) -> None:
    from yolov8.data import pseudo_labeler as pseudo_module

    started = Event()

    class BlockingPseudoLabeler:
        def __init__(self, _model_path: str) -> None:
            pass

        def generate_yolo_labels(self, **kwargs):
            started.set()
            should_cancel = kwargs["should_cancel"]
            while not should_cancel():
                time.sleep(0.005)
            return {
                "success": 3,
                "empty_or_filtered": 1,
                "output_dir": kwargs["output_labels_dir"],
                "cancelled": True,
            }

    monkeypatch.setattr(
        pseudo_module,
        "PseudoLabeler",
        BlockingPseudoLabeler,
    )
    model_path = tmp_path / "teacher.pt"
    model_path.write_bytes(b"model")
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    output_dir = tmp_path / "labels"
    dialog = dialog_module.PseudoLabelDialog()
    qtbot.addWidget(dialog)
    dialog._model_path.setText(str(model_path))
    dialog._img_dir.setText(str(image_dir))
    dialog._out_dir.setText(str(output_dir))

    try:
        dialog._on_run()
        qtbot.waitUntil(started.is_set, timeout=2_000)
        assert dialog.t is not None and dialog.t.isRunning()
        assert dialog.btn_run.isEnabled() is False
        assert dialog.btn_cancel.isEnabled() is True

        dialog._on_cancel()
        qtbot.waitUntil(lambda: dialog.t is None, timeout=2_000)

        assert "任务已取消" in dialog.log_txt.toPlainText()
        assert "取消前生成件数: 3" in dialog.log_txt.toPlainText()
        assert dialog.btn_run.isEnabled() is True
        assert dialog.btn_cancel.isEnabled() is False
    finally:
        assert dialog.shutdown_background_tasks(timeout_ms=2_000) is True


def test_pseudo_label_dialog_shutdown_retains_thread_after_timeout(
    qtbot,
) -> None:
    dialog = dialog_module.PseudoLabelDialog()
    qtbot.addWidget(dialog)

    class ThreadStub:
        stop_requested = False

        @staticmethod
        def isRunning() -> bool:
            return True

        def request_stop(self) -> None:
            self.stop_requested = True

        @staticmethod
        def wait(_timeout_ms: int) -> bool:
            return False

    thread = ThreadStub()
    dialog.t = thread

    assert dialog.shutdown_background_tasks(timeout_ms=0) is False
    assert thread.stop_requested is True
    assert dialog.t is thread


def test_pseudo_label_dialog_shutdown_config_is_synchronized() -> None:
    values = []
    for relative_path in CONFIG_FILES:
        document = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        values.append(
            document["gui"]["defaults"]["pseudo_label_dialog"][
                "background_thread_shutdown_timeout_ms"
            ]
        )

    assert values == [3000] * len(CONFIG_FILES)
