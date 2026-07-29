from __future__ import annotations

from pathlib import Path

import yaml

from yolov8.gui.dialogs import precision_align_dialog as dialog_module
from yolov8.utils import model_manager as model_manager_module


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


def test_precision_align_dialog_recovers_after_worker_error(
    qtbot,
    monkeypatch,
    tmp_path,
) -> None:
    paths = [tmp_path / name for name in ("source.pt", "export.onnx", "image.jpg")]
    for path in paths:
        path.write_bytes(b"fixture")
    monkeypatch.setattr(
        model_manager_module.model_manager,
        "get_model",
        lambda _path: (_ for _ in ()).throw(RuntimeError("load failed")),
    )
    dialog = dialog_module.PrecisionAlignDialog()
    qtbot.addWidget(dialog)
    dialog.pt_edit.setText(str(paths[0]))
    dialog.eg_edit.setText(str(paths[1]))
    dialog.img_edit.setText(str(paths[2]))

    dialog._run()
    qtbot.waitUntil(lambda: dialog.thread is None, timeout=3_000)

    assert dialog.btn_run.isEnabled() is True
    assert dialog.cancel_button.isEnabled() is False
    assert "load failed" in dialog.log_txt.toPlainText()


def test_precision_align_dialog_shutdown_retains_thread_after_timeout(qtbot) -> None:
    dialog = dialog_module.PrecisionAlignDialog()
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
    dialog.thread = thread

    assert dialog.shutdown_background_tasks(timeout_ms=0) is False
    assert thread.stop_requested is True
    assert dialog.thread is thread


def test_precision_align_dialog_config_is_synchronized() -> None:
    settings = []
    for relative_path in CONFIG_FILES:
        document = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        settings.append(document["gui"]["defaults"]["precision_align_dialog"])

    assert all(value == settings[0] for value in settings)
    assert settings[0]["background_thread_shutdown_timeout_ms"] == 3000
    assert settings[0]["perfect_iou_threshold"] > settings[0][
        "high_fidelity_iou_threshold"
    ]
    assert settings[0]["perfect_match_ratio"] > settings[0][
        "high_fidelity_match_ratio"
    ]
