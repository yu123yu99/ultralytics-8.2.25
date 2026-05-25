import builtins
import os

from watchdog.events import FileModifiedEvent

from yolov8.deployment import asset_hub
from yolov8.utils import config_hot_reload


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


def _fail_print(*_args, **_kwargs):
    raise AssertionError("print called")


def test_config_hot_reload_service_paths_use_logger_instead_of_print(monkeypatch, tmp_path):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(config_hot_reload, "logger", fake_logger)
    monkeypatch.setattr(builtins, "print", _fail_print)

    missing_config = tmp_path / "missing.yaml"
    hot_reload = config_hot_reload.ConfigHotReload(
        config_path=str(missing_config),
        reload_callback=lambda: None,
        auto_start=False,
    )

    hot_reload.start()
    hot_reload.is_running = True
    hot_reload.start()

    messages = [call[0] for call in fake_logger.warning_calls + fake_logger.info_calls]
    assert any("does not exist" in message for message in messages)
    assert any("already running" in message for message in messages)


def test_config_file_handler_uses_logger_for_reload_events(monkeypatch, tmp_path):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(config_hot_reload, "logger", fake_logger)
    monkeypatch.setattr(builtins, "print", _fail_print)

    config_path = tmp_path / "config.yaml"
    config_path.write_text("training: {}\nmodel: {}\n", encoding="utf-8")
    reload_calls = {"count": 0}
    handler = config_hot_reload.ConfigFileHandler(
        config_path=config_path,
        reload_callback=lambda: reload_calls.__setitem__("count", reload_calls["count"] + 1),
    )
    config_path.write_text("training: {epochs: 2}\nmodel: {}\n", encoding="utf-8")

    handler.on_modified(FileModifiedEvent(str(config_path)))

    assert reload_calls["count"] == 1
    assert any("Detected config file change" in call[0] for call in fake_logger.info_calls)
    assert any("Config reloaded successfully" in call[0] for call in fake_logger.info_calls)


def test_config_file_handler_does_not_mark_rejected_reload_successful(monkeypatch, tmp_path):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(config_hot_reload, "logger", fake_logger)
    monkeypatch.setattr(builtins, "print", _fail_print)

    config_path = tmp_path / "config.yaml"
    config_path.write_text("training: {}\nmodel: {}\n", encoding="utf-8")
    handler = config_hot_reload.ConfigFileHandler(config_path=config_path, reload_callback=lambda: False)
    original_hash = handler.last_hash
    config_path.write_text("invalid: true\n", encoding="utf-8")

    handler.on_modified(FileModifiedEvent(str(config_path)))

    assert handler.last_hash == original_hash
    assert any("reload rejected" in call[0] for call in fake_logger.warning_calls)
    assert not any("reloaded successfully" in call[0] for call in fake_logger.info_calls)


def test_config_validation_failure_uses_logger_instead_of_print(monkeypatch, tmp_path):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(config_hot_reload, "logger", fake_logger)
    monkeypatch.setattr(builtins, "print", _fail_print)

    hot_reload = config_hot_reload.ConfigHotReload(
        config_path=str(tmp_path / "config.yaml"),
        reload_callback=lambda: (_ for _ in ()).throw(AssertionError("callback should not run")),
        validation_func=lambda _path: False,
        auto_start=False,
    )

    assert hot_reload._reload_with_validation() is False

    assert any("validation failed" in call[0] for call in fake_logger.warning_calls)


def test_asset_hub_hot_sync_uses_logger_and_restores_cwd(monkeypatch, tmp_path):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(builtins, "print", _fail_print)
    monkeypatch.setattr(asset_hub, "YOLO", lambda _model_name: (_ for _ in ()).throw(RuntimeError("download failed")))

    start_cwd = os.getcwd()
    hub = asset_hub.AssetHub(target_path=str(tmp_path / "weights"), logger_override=fake_logger)
    hub.hot_sync(["missing.pt"])

    assert os.getcwd() == start_cwd
    assert any("Hot-syncing" in call[0] for call in fake_logger.info_calls)
    assert any("sync failed" in call[0] for call in fake_logger.error_calls)
    assert fake_logger.error_calls[-1][2].get("exc_info") is True
