import pytest

from yolov8.gui.widgets.market_plugin_runtime import (
    PluginRuntimeController,
    PluginRuntimeError,
    RuntimeConfigOverlay,
)
from yolov8.plugins import PluginNotAvailable
from yolov8.plugins.tts import TTSPlugin


class _Config:
    def __init__(self, values=None):
        self.values = values or {}

    def get(self, key, default=None):
        return self.values.get(key, default)


def test_runtime_config_overlay_does_not_mutate_persisted_config():
    config = _Config({"plugins.demo.enabled": False})
    overlay = RuntimeConfigOverlay(config, {"plugins.demo.enabled": True})

    assert overlay.get("plugins.demo.enabled") is True
    assert config.get("plugins.demo.enabled") is False


def test_runtime_controller_rejects_false_running_status_and_cleans_up():
    events = []

    class _NoOpPlugin:
        def __init__(self, cfg=None):
            self.is_running = False

        def start(self):
            events.append("start")

        def stop(self):
            events.append("stop")

    plugin = {"_custom_cls": _NoOpPlugin, "runtime_manageable": True}

    with pytest.raises(PluginRuntimeError, match="未进入运行状态"):
        PluginRuntimeController().start(plugin, _Config())

    assert events == ["start", "stop"]


def test_runtime_controller_forces_enabled_only_for_manual_session():
    class _ConfigAwarePlugin:
        def __init__(self, cfg=None):
            self.cfg = cfg
            self.is_running = False

        def start(self):
            self.is_running = self.cfg.get("plugins.demo.enabled", False)

        def stop(self):
            self.is_running = False

    config = _Config({"plugins.demo.enabled": False})
    plugin = {
        "_custom_cls": _ConfigAwarePlugin,
        "runtime_manageable": True,
        "config_enabled_key": "plugins.demo.enabled",
    }

    instance = PluginRuntimeController().start(plugin, config)

    assert instance.is_running is True
    assert config.get("plugins.demo.enabled") is False


def test_runtime_controller_connects_plugin_error_signal_before_start():
    class _Signal:
        def __init__(self):
            self.callback = None

        def connect(self, callback):
            self.callback = callback

        def emit(self, message):
            self.callback(message)

    class _Plugin:
        def __init__(self, cfg=None):
            self.runtime_error = _Signal()
            self.is_running = False

        def start(self):
            self.is_running = True

        def stop(self):
            self.is_running = False

    errors = []
    instance = PluginRuntimeController().start(
        {"_custom_cls": _Plugin}, _Config(), error_callback=errors.append
    )

    instance.runtime_error.emit("设备断开")

    assert errors == ["设备断开"]


def test_runtime_controller_rejects_non_lifecycle_component():
    plugin = {
        "runtime_manageable": False,
        "runtime_note": "请前往专用页面管理",
    }

    with pytest.raises(PluginRuntimeError, match="专用页面"):
        PluginRuntimeController().start(plugin, _Config())


def test_tts_reports_unsupported_engine_as_runtime_error():
    plugin = TTSPlugin(
        cfg=_Config(
            {
                "plugins.tts.enabled": True,
                "plugins.tts.engine": "unsupported",
                "plugins.tts.rate": 150,
                "plugins.tts.volume": 0.9,
            }
        )
    )

    with pytest.raises(PluginNotAvailable, match="不支持的 TTS 引擎"):
        plugin.start()
