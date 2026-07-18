from unittest.mock import patch

from PySide6.QtGui import QCloseEvent

from yolov8.gui.dialogs.model_optimizer_dialog import (
    ModelOptimizerDialog,
    ModelOptimizerThread,
)


def test_optimizer_thread_forwards_request_and_emits_success(tmp_path):
    source = tmp_path / "model.pt"
    source.write_bytes(b"weights")
    artifact = tmp_path / "model.onnx"
    artifact.write_bytes(b"onnx")
    calls = []
    successes = []
    failures = []

    def optimize(model_path, **kwargs):
        calls.append((model_path, kwargs))
        return artifact

    thread = ModelOptimizerThread(
        str(source), "onnx", False, True, optimize_func=optimize
    )
    thread.finished_signal.connect(successes.append)
    thread.failed_signal.connect(failures.append)

    thread.run()

    assert calls == [(str(source), {"format": "onnx", "int8": False, "fp16": True})]
    assert successes == [str(artifact)]
    assert failures == []


def test_optimizer_thread_emits_failure_without_fake_success():
    failures = []

    def fail(*_args, **_kwargs):
        raise RuntimeError("backend failed")

    thread = ModelOptimizerThread("model.pt", "onnx", False, False, optimize_func=fail)
    thread.failed_signal.connect(failures.append)

    thread.run()

    assert failures == ["backend failed"]


def test_dialog_validates_model_before_starting_thread(qapp, tmp_path):
    dialog = ModelOptimizerDialog()
    dialog.model_path_edit.setText(str(tmp_path / "missing.pt"))

    with patch(
        "yolov8.gui.dialogs.model_optimizer_dialog.QMessageBox.warning"
    ) as warning:
        dialog.start_optimization()

    assert warning.call_count == 1
    assert dialog.process_thread is None
    assert dialog.optimize_button.isEnabled()


def test_dialog_disables_controls_during_export_and_restores_them(qapp, tmp_path):
    source = tmp_path / "model.pt"
    source.write_bytes(b"weights")
    dialog = ModelOptimizerDialog()
    dialog.model_path_edit.setText(str(source))

    with patch.object(ModelOptimizerThread, "start") as start:
        dialog.start_optimization()

    start.assert_called_once_with()
    assert not dialog.optimize_button.isEnabled()
    assert not dialog.model_path_edit.isEnabled()
    assert not dialog.progress_bar.isHidden()

    dialog._on_thread_finished()

    assert dialog.process_thread is None
    assert dialog.optimize_button.isEnabled()
    assert dialog.model_path_edit.isEnabled()
    assert not dialog.progress_bar.isVisible()


def test_dialog_precision_options_follow_export_backend(qapp):
    dialog = ModelOptimizerDialog()

    dialog.format_combo.setCurrentText("engine")
    assert dialog.int8_checkbox.isEnabled()
    dialog.int8_checkbox.setChecked(True)
    dialog.fp16_checkbox.setChecked(True)
    assert dialog.fp16_checkbox.isChecked()
    assert not dialog.int8_checkbox.isChecked()

    dialog.format_combo.setCurrentText("onnx")
    assert not dialog.int8_checkbox.isEnabled()
    assert not dialog.int8_checkbox.isChecked()


def test_dialog_refuses_close_while_worker_is_running(qapp):
    class RunningThread:
        @staticmethod
        def isRunning():
            return True

    dialog = ModelOptimizerDialog()
    dialog.process_thread = RunningThread()
    event = QCloseEvent()

    with patch(
        "yolov8.gui.dialogs.model_optimizer_dialog.QMessageBox.information"
    ) as information:
        dialog.closeEvent(event)

    information.assert_called_once()
    assert not event.isAccepted()
