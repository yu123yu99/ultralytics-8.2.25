import sys
import threading
import importlib
from pathlib import Path

from yolov8.utils import version_checker
from yolov8.utils.common import env_config
from yolov8.utils.common import path as path_module
from yolov8.utils.common import progress_tracker

retry_module = importlib.import_module("yolov8.utils.common.retry")


class _FakeLogger:
    def __init__(self):
        self.debug_calls = []
        self.info_calls = []
        self.warning_calls = []
        self.error_calls = []

    def debug(self, message, *args, **kwargs):
        self.debug_calls.append((message, args, kwargs))

    def info(self, message, *args, **kwargs):
        self.info_calls.append((message, args, kwargs))

    def warning(self, message, *args, **kwargs):
        self.warning_calls.append((message, args, kwargs))

    def error(self, message, *args, **kwargs):
        self.error_calls.append((message, args, kwargs))


def test_config_transaction_lock_logs_unlock_failure(monkeypatch, tmp_path):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(env_config, "logger", fake_logger)

    manager = object.__new__(env_config.ConfigManager)
    manager._lock = threading.Lock()
    manager._lock_file = tmp_path / "config.lock"

    def _fake_locking(_fd, mode, _size):
        if mode == env_config.msvcrt.LK_UNLCK:
            raise OSError("unlock failed")

    monkeypatch.setattr(env_config.msvcrt, "locking", _fake_locking)

    with manager.transaction_lock():
        pass

    assert any("lock release failed" in call[0] for call in fake_logger.debug_calls)
    assert fake_logger.debug_calls[-1][2].get("exc_info") is True


def test_path_statistics_logs_failed_path_resolution(monkeypatch):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(path_module, "logger", fake_logger)

    class _BrokenConfig:
        def get(self, *_args, **_kwargs):
            raise RuntimeError("config unavailable")

    helper = path_module.PathHelper(_BrokenConfig())

    stats = helper.get_path_statistics()

    assert stats["resolved_paths"] == {}
    assert any("Path statistics collection failed" in call[0] for call in fake_logger.debug_calls)
    assert fake_logger.debug_calls[-1][2].get("exc_info") is True


def test_progress_tracker_logs_persist_cleanup_failure(monkeypatch, tmp_path):
    fake_logger = _FakeLogger()
    persist_file = tmp_path / "progress.json"
    persist_file.write_text("{}", encoding="utf-8")

    tracker = object.__new__(progress_tracker.ProgressTracker)
    tracker.pbar = None
    tracker.persist = True
    tracker.persist_file = persist_file
    tracker.logger = fake_logger
    tracker.description = "test"
    tracker.get_status = lambda: {
        "completed": 0,
        "total": 1,
        "failed": 0,
        "elapsed_time": 0,
        "average_speed": 0.0,
    }

    def _broken_unlink(_self):
        raise OSError("cleanup failed")

    monkeypatch.setattr(Path, "unlink", _broken_unlink)

    progress_tracker.ProgressTracker.close(tracker)

    assert any("Progress persistence cleanup failed" in call[0] for call in fake_logger.debug_calls)
    assert fake_logger.debug_calls[-1][2].get("exc_info") is True


def test_retry_logs_failed_retry_callback():
    fake_logger = _FakeLogger()
    calls = {"count": 0}

    def _broken_on_retry(_attempt, _exc):
        raise RuntimeError("callback failed")

    @retry_module.retry(max_attempts=2, backoff="fixed", initial_delay=0, on_retry=_broken_on_retry, logger=fake_logger)
    def _flaky():
        calls["count"] += 1
        if calls["count"] == 1:
            raise OSError("transient")
        return "ok"

    assert _flaky() == "ok"
    assert any("Retry callback failed" in call[0] for call in fake_logger.debug_calls)
    assert fake_logger.debug_calls[-1][2].get("exc_info") is True


def test_version_checker_logs_stdout_reconfigure_failure(monkeypatch):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(version_checker, "logger", fake_logger)
    monkeypatch.setattr(sys, "platform", "win32")

    class _BrokenStdout:
        def __init__(self):
            self.output = []

        def reconfigure(self, **_kwargs):
            raise OSError("encoding unavailable")

        def write(self, text):
            self.output.append(text)

        def flush(self):
            return None

    monkeypatch.setattr(sys, "stdout", _BrokenStdout())
    monkeypatch.setattr(
        version_checker,
        "generate_compatibility_report",
        lambda: {
            "python": {"message": "ok"},
            "core_dependencies": {},
            "optional_dependencies": {},
            "summary": {"critical_issues": 0, "warnings": 0, "total_issues": 0},
        },
    )

    assert version_checker.print_compatibility_report() is True
    assert any("stdout UTF-8 reconfigure failed" in call[0] for call in fake_logger.debug_calls)
    assert fake_logger.debug_calls[-1][2].get("exc_info") is True
