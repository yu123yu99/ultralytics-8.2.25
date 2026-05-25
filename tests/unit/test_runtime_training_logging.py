import logging
import types

import yolov8.utils.shared_buffer as shared_buffer
import yolov8.utils.training_callbacks as training_callbacks
import yolov8.utils.training_monitor as training_monitor
from yolov8.utils.system import runtime_guardian


class _FakeLogger:
    def __init__(self):
        self.debug_calls = []
        self.info_calls = []

    def debug(self, message, *args, **kwargs):
        self.debug_calls.append((message, args, kwargs))

    def info(self, message, *args, **kwargs):
        self.info_calls.append((message, args, kwargs))


def test_shared_buffer_unlink_failure_is_logged(monkeypatch):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(shared_buffer, "logger", fake_logger)

    class _BrokenSharedMemory:
        def unlink(self):
            raise OSError("unlink denied")

    buffer = object.__new__(shared_buffer.SharedImageBuffer)
    buffer.shm = _BrokenSharedMemory()

    shared_buffer.SharedImageBuffer.unlink(buffer)

    assert buffer.shm is None
    assert any("unlink failed" in call[0] for call in fake_logger.debug_calls)
    assert fake_logger.debug_calls[-1][2].get("exc_info") is True


def test_training_callbacks_logger_fallback_failure_is_logged(monkeypatch, caplog):
    def _broken_get_logger(_name):
        raise RuntimeError("logger backend broken")

    monkeypatch.setattr(training_callbacks, "_get_logger", _broken_get_logger)
    caplog.set_level(logging.DEBUG, logger=training_callbacks.__name__)

    logger = training_callbacks._ensure_logger()

    assert logger.name == training_callbacks.__name__
    assert "TrainingMonitorCallback logger initialization failed" in caplog.text


def test_training_callbacks_metrics_extraction_failure_is_logged():
    fake_logger = _FakeLogger()
    callback = training_callbacks.TrainingMonitorCallback(
        training_monitor=types.SimpleNamespace(),
        logger=fake_logger,
    )

    class _BrokenTrainer:
        @property
        def metrics(self):
            raise RuntimeError("metrics unavailable")

    assert callback._extract_metrics(_BrokenTrainer()) == {}
    assert any("metrics extraction failed" in call[0] for call in fake_logger.debug_calls)
    assert fake_logger.debug_calls[-1][2].get("exc_info") is True


def test_training_monitor_logger_fallback_failure_is_logged(monkeypatch, caplog):
    def _broken_get_logger(_name):
        raise RuntimeError("logger backend broken")

    monkeypatch.setattr(training_monitor, "_get_logger", _broken_get_logger)
    caplog.set_level(logging.DEBUG, logger=training_monitor.__name__)

    logger = training_monitor._ensure_logger()

    assert logger.name == training_monitor.__name__
    assert "TrainingMonitor logger initialization failed" in caplog.text


def test_runtime_guardian_process_termination_failure_is_logged(monkeypatch):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(runtime_guardian, "logger", fake_logger)

    class _BrokenProcess:
        pid = 12345

        def name(self):
            raise RuntimeError("process disappeared")

    guardian = runtime_guardian.RuntimeGuardian()
    guardian._terminate_process(_BrokenProcess())

    assert any("process termination failed" in call[0] for call in fake_logger.debug_calls)
    assert fake_logger.debug_calls[-1][2].get("exc_info") is True
