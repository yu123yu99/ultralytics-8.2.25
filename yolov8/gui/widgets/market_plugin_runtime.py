"""Runtime lifecycle helpers for the plugin market."""
from __future__ import annotations

import importlib
import logging
from typing import Any, Callable, Mapping


logger = logging.getLogger(__name__)


class PluginRuntimeError(RuntimeError):
    """Raised when a market plugin cannot satisfy its lifecycle contract."""


class RuntimeConfigOverlay:
    """Read-through configuration that applies temporary runtime overrides."""

    def __init__(self, config: Any, overrides: Mapping[str, Any]) -> None:
        self._config = config
        self._overrides = dict(overrides)

    def get(self, key: str, default: Any = None) -> Any:
        if key in self._overrides:
            return self._overrides[key]
        return self._config.get(key, default)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._config, name)


class PluginRuntimeController:
    """Construct, start, stop and verify one plugin instance."""

    _STATUS_ATTRIBUTES = ("is_running", "enabled")

    @staticmethod
    def is_manageable(plugin: Mapping[str, Any]) -> bool:
        return bool(plugin.get("runtime_manageable", True))

    def start(
        self,
        plugin: Mapping[str, Any],
        config: Any,
        error_callback: Callable[[str], None] | None = None,
    ) -> object:
        if not self.is_manageable(plugin):
            note = plugin.get("runtime_note", "该组件不支持从插件市场直接启动")
            raise PluginRuntimeError(str(note))

        plugin_class = self._resolve_class(plugin)
        enabled_key = plugin.get("config_enabled_key")
        runtime_config = RuntimeConfigOverlay(config, {str(enabled_key): True}) if enabled_key else config
        instance = plugin_class(cfg=runtime_config)
        runtime_error = getattr(instance, "runtime_error", None)
        connect_error = getattr(runtime_error, "connect", None)
        if error_callback is not None and callable(connect_error):
            connect_error(error_callback)
        start = getattr(instance, "start", None)
        if not callable(start):
            raise PluginRuntimeError("插件未实现 start() 生命周期方法")

        try:
            start()
            running = self.running_state(instance)
            if running is False:
                raise PluginRuntimeError("插件启动后未进入运行状态")
            return instance
        except Exception:
            self._best_effort_stop(instance)
            raise

    def stop(self, instance: object) -> None:
        stop = getattr(instance, "stop", None)
        if not callable(stop):
            raise PluginRuntimeError("插件未实现 stop() 生命周期方法")
        stop()
        if self.running_state(instance) is True:
            raise PluginRuntimeError("插件在停止超时后仍处于运行状态")

    def running_state(self, instance: object) -> bool | None:
        for attribute_name in self._STATUS_ATTRIBUTES:
            if not hasattr(instance, attribute_name):
                continue
            value = getattr(instance, attribute_name)
            if callable(value):
                value = value()
            return bool(value)
        is_running = getattr(instance, "isRunning", None)
        if callable(is_running):
            return bool(is_running())
        return None

    @staticmethod
    def _resolve_class(plugin: Mapping[str, Any]):
        plugin_class = plugin.get("_custom_cls")
        if plugin_class is not None:
            return plugin_class
        module = importlib.import_module(str(plugin["module"]))
        return getattr(module, str(plugin["class"]))

    @staticmethod
    def _best_effort_stop(instance: object) -> None:
        stop = getattr(instance, "stop", None)
        if callable(stop):
            try:
                stop()
            except Exception as exc:
                logger.warning("Plugin runtime cleanup failed: %s", exc)


__all__ = ["PluginRuntimeController", "PluginRuntimeError", "RuntimeConfigOverlay"]
