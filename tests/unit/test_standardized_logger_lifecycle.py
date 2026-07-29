import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOGGER_MODULE = PROJECT_ROOT / "yolov8" / "utils" / "common" / "standardized_logger.py"


def _run_logger_script(tmp_path: Path, body: str) -> dict:
    bootstrap = f"""
import importlib.util
import json
from pathlib import Path
import sys
import threading

spec = importlib.util.spec_from_file_location("_logger_lifecycle_test", {str(LOGGER_MODULE)!r})
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
"""
    env = os.environ.copy()
    env.pop("PYTEST_CURRENT_TEST", None)
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(bootstrap + body)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    result_line = next(line for line in result.stdout.splitlines() if line.startswith("RESULT:"))
    return json.loads(result_line.removeprefix("RESULT:"))


def test_default_logger_has_no_background_thread_or_file_side_effect(tmp_path):
    result = _run_logger_script(
        tmp_path,
        """
before = {id(thread) for thread in threading.enumerate()}
logger = m.LoggerManager.get_logger("audit.default")
new_threads = [thread for thread in threading.enumerate() if id(thread) not in before]
payload = {
    "listener": logger.listener is not None,
    "queue_handler": logger.queue_handler is not None,
    "monitor_threads": [thread.name for thread in new_threads if thread.name == "_monitor"],
    "logs_created": Path("logs").exists(),
}
m.LoggerManager.cleanup()
print("RESULT:" + json.dumps(payload))
""",
    )

    assert result == {
        "listener": False,
        "queue_handler": False,
        "monitor_threads": [],
        "logs_created": False,
    }


def test_setting_defaults_is_lazy_until_a_logger_is_requested(tmp_path):
    result = _run_logger_script(
        tmp_path,
        """
config = m.LogConfig(
    console_output=False,
    file_output=True,
    enable_error_file=True,
    async_queue=True,
    log_dir="runtime-logs",
)
m.setup_logging(config)
listener_threads = [
    thread
    for thread in threading.enumerate()
    if getattr(getattr(thread, "_target", None), "__qualname__", "") == "QueueListener._monitor"
]
payload = {
    "pipelines": len(m.LoggerManager._pipelines),
    "listener_threads": len(listener_threads),
    "logs_created": Path("runtime-logs").exists(),
}
m.LoggerManager.cleanup()
print("RESULT:" + json.dumps(payload))
""",
    )

    assert result == {
        "pipelines": 0,
        "listener_threads": 0,
        "logs_created": False,
    }


def test_equivalent_loggers_share_one_synchronous_file_pipeline(tmp_path):
    result = _run_logger_script(
        tmp_path,
        """
config = m.LogConfig(
    console_output=False,
    file_output=True,
    enable_error_file=False,
    log_dir="runtime-logs",
)
first = m.LoggerManager.get_logger("audit.shared.first", config)
second = m.LoggerManager.get_logger("audit.shared.second", config)
file_handlers = [
    handler
    for handler in first._pipeline.sink_handlers
    if isinstance(handler, m.logging.handlers.RotatingFileHandler)
]
first.info("first-record")
second.info("second-record")
first._pipeline.flush()
content = Path("runtime-logs/yolov8.log").read_text(encoding="utf-8")
payload = {
    "same_pipeline": first._pipeline is second._pipeline,
    "file_handlers": len(file_handlers),
    "first_record": "first-record" in content,
    "second_record": "second-record" in content,
}
m.LoggerManager.cleanup()
print("RESULT:" + json.dumps(payload))
""",
    )

    assert result == {
        "same_pipeline": True,
        "file_handlers": 1,
        "first_record": True,
        "second_record": True,
    }


def test_async_loggers_share_one_listener_and_cleanup_stops_it(tmp_path):
    result = _run_logger_script(
        tmp_path,
        """
before = {id(thread) for thread in threading.enumerate()}
config = m.LogConfig(
    console_output=False,
    file_output=True,
    enable_error_file=False,
    async_queue=True,
    log_dir="runtime-logs",
)
first = m.LoggerManager.get_logger("audit.async.first", config)
second = m.LoggerManager.get_logger("audit.async.second", config)
listener_thread = first.listener._thread
new_listener_threads = [
    thread
    for thread in threading.enumerate()
    if id(thread) not in before
    and getattr(getattr(thread, "_target", None), "__qualname__", "") == "QueueListener._monitor"
]
first.info("async-first")
second.info("async-second")
m.LoggerManager.cleanup()
content = Path("runtime-logs/yolov8.log").read_text(encoding="utf-8")
payload = {
    "same_pipeline": first._pipeline is second._pipeline,
    "one_listener": len(new_listener_threads) == 1,
    "listener_stopped": not listener_thread.is_alive(),
    "first_record": "async-first" in content,
    "second_record": "async-second" in content,
}
print("RESULT:" + json.dumps(payload))
""",
    )

    assert result == {
        "same_pipeline": True,
        "one_listener": True,
        "listener_stopped": True,
        "first_record": True,
        "second_record": True,
    }


def test_default_reconfiguration_preserves_existing_wrapper(tmp_path):
    result = _run_logger_script(
        tmp_path,
        """
logger = m.LoggerManager.get_logger("audit.reconfigure")
original_pipeline = logger._pipeline
config = m.LogConfig(
    level="DEBUG",
    console_output=False,
    file_output=True,
    enable_error_file=False,
    log_dir="runtime-logs",
)
m.LoggerManager.set_default_config(config)
same_logger = m.LoggerManager.get_logger("audit.reconfigure")
same_logger.info("reconfigured-record")
same_logger._pipeline.flush()
payload = {
    "same_wrapper": same_logger is logger,
    "pipeline_changed": same_logger._pipeline is not original_pipeline,
    "level": same_logger.logger.level,
    "record_written": "reconfigured-record"
        in Path("runtime-logs/yolov8.log").read_text(encoding="utf-8"),
}
m.LoggerManager.cleanup()
print("RESULT:" + json.dumps(payload))
""",
    )

    assert result == {
        "same_wrapper": True,
        "pipeline_changed": True,
        "level": 10,
        "record_written": True,
    }


def test_cleanup_is_idempotent_and_releases_listener_and_file(tmp_path):
    result = _run_logger_script(
        tmp_path,
        """
config = m.LogConfig(
    console_output=False,
    file_output=True,
    enable_error_file=False,
    async_queue=True,
    log_dir="runtime-logs",
)
logger = m.LoggerManager.get_logger("audit.cleanup", config)
listener_thread = logger.listener._thread
file_handler = next(
    handler
    for handler in logger._pipeline.sink_handlers
    if isinstance(handler, m.logging.handlers.RotatingFileHandler)
)
logger.info("cleanup-record")
m.LoggerManager.cleanup()
m.LoggerManager.cleanup()
log_path = Path("runtime-logs/yolov8.log")
log_path.unlink()
payload = {
    "listener_stopped": not listener_thread.is_alive(),
    "stream_released": file_handler.stream is None,
    "file_deleted": not log_path.exists(),
    "manager_loggers": len(m.LoggerManager._loggers),
    "manager_pipelines": len(m.LoggerManager._pipelines),
}
print("RESULT:" + json.dumps(payload))
""",
    )

    assert result == {
        "listener_stopped": True,
        "stream_released": True,
        "file_deleted": True,
        "manager_loggers": 0,
        "manager_pipelines": 0,
    }


def test_legacy_setup_logger_arguments_return_a_working_logger(tmp_path):
    result = _run_logger_script(
        tmp_path,
        """
logger = m.setup_logger(
    name="audit.legacy",
    level="DEBUG",
    log_file="legacy-logs/runtime.log",
    console=False,
    max_file_size=2048,
    backup_count=2,
)
logger.debug("legacy-record")
logger._pipeline.flush()
log_path = Path("legacy-logs/runtime.log")
payload = {
    "logger_returned": isinstance(logger, m.StandardizedLogger),
    "record_written": "legacy-record" in log_path.read_text(encoding="utf-8"),
    "max_file_size": logger.config.max_file_size,
    "backup_count": logger.config.backup_count,
}
m.LoggerManager.cleanup()
print("RESULT:" + json.dumps(payload))
""",
    )

    assert result == {
        "logger_returned": True,
        "record_written": True,
        "max_file_size": 2048,
        "backup_count": 2,
    }


def test_cleanup_tolerates_console_stream_closed_before_atexit(tmp_path):
    result = _run_logger_script(
        tmp_path,
        """
import io

logger = m.LoggerManager.get_logger("audit.closed-stream")
console_handler = next(
    handler
    for handler in logger._pipeline.sink_handlers
    if isinstance(handler, m.SafeStreamHandler)
)
captured_stream = io.StringIO()
console_handler.setStream(captured_stream)
captured_stream.close()
m.LoggerManager.cleanup()
print("RESULT:" + json.dumps({"cleanup_completed": True}))
""",
    )

    assert result == {"cleanup_completed": True}


def test_console_logging_escapes_characters_unsupported_by_stream_encoding(
    tmp_path,
):
    result = _run_logger_script(
        tmp_path,
        """
import io

logger = m.LoggerManager.get_logger("audit.ascii-console")
console_handler = next(
    handler
    for handler in logger._pipeline.sink_handlers
    if isinstance(handler, m.SafeStreamHandler)
)
buffer = io.BytesIO()
ascii_stream = io.TextIOWrapper(
    buffer,
    encoding="ascii",
    errors="strict",
)
console_handler.setStream(ascii_stream)
logger.info("TensorRT ready: \u2713")
ascii_stream.flush()
rendered = buffer.getvalue().decode("ascii")
console_handler.setStream(sys.stdout)
m.LoggerManager.cleanup()
print("RESULT:" + json.dumps({"rendered": rendered}))
""",
    )

    assert "TensorRT ready: \\u2713" in result["rendered"]
