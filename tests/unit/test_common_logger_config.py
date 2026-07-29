from pathlib import Path


class _Config:
    def __init__(self, values):
        self._values = values

    def get(self, key, default=None):
        return self._values.get(key, default)


def test_init_logger_config_uses_callers_configured_log_path(monkeypatch, tmp_path):
    from yolov8.utils.common import logger as logger_module

    configured_path = tmp_path / "custom-logs" / "runtime.log"
    config = _Config(
        {
            "logging.level": "WARNING",
            "logging.console": False,
            "logging.file": str(configured_path),
            "logging.file_output": False,
            "logging.enable_error_file": False,
            "logging.async_queue": True,
        }
    )
    captured = []
    monkeypatch.setattr(
        logger_module.LoggerManager,
        "set_default_config",
        staticmethod(captured.append),
    )

    logger_module.init_logger_config(config)

    assert len(captured) == 1
    log_config = captured[0]
    assert Path(log_config.log_dir) == configured_path.parent
    assert log_config.main_log_file == configured_path.name
    assert log_config.level == "WARNING"
    assert log_config.console_output is False
    assert log_config.file_output is False
    assert log_config.enable_error_file is False
    assert log_config.async_queue is True
