#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime plugin discovery and lifecycle management."""

from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import inspect
import logging
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Optional

from yolov8.plugins import BasePlugin


class PluginManager:
    """Discover, load, enable, and unload runtime plugins."""

    def __init__(
        self,
        cfg: Any = None,
        plugin_dir: str | Path = "plugins",
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.cfg = cfg
        self.plugin_dir = self._resolve_plugin_dir(plugin_dir)
        self.logger = logger or logging.getLogger(__name__)
        self.plugins: dict[str, BasePlugin] = {}
        self.detection_hooks: list[Any] = []
        self.ui_plugins: list[Any] = []

    def _resolve_plugin_dir(self, plugin_dir: str | Path) -> Path:
        configured = Path(plugin_dir)
        if configured.is_absolute():
            return configured.resolve()

        configured_root = None
        if self.cfg is not None:
            configured_root = self.cfg.get("paths.root", None)
        if configured_root:
            return (Path(str(configured_root)) / "yolov8" / configured).resolve()

        package_root = Path(__file__).resolve().parents[1]
        return (package_root / configured).resolve()

    def discover_and_load(self) -> list[str]:
        """Load valid Python plugin modules and return registered plugin names."""
        if not self.plugin_dir.is_dir():
            self.logger.warning("Plugin directory does not exist: %s", self.plugin_dir)
            return []

        loaded: list[str] = []
        self.logger.info("Scanning plugins in %s", self.plugin_dir)
        for source_path in self._iter_plugin_sources():
            try:
                self._validate_plugin_source(source_path)
                module = self._load_module(source_path)
                loaded.extend(self._extract_plugins_from_module(module))
            except Exception as exc:
                self.logger.error(
                    "Failed to load plugin source %s: %s",
                    source_path.name,
                    exc,
                )
        return loaded

    def _iter_plugin_sources(self):
        for entry in sorted(self.plugin_dir.iterdir(), key=lambda path: path.name):
            if entry.name.startswith(".") or entry.name == "__pycache__":
                continue
            if entry.is_file() and entry.suffix == ".py":
                if entry.name != "__init__.py":
                    yield entry
                continue
            package_init = entry / "__init__.py"
            if entry.is_dir() and package_init.is_file():
                yield package_init

    @staticmethod
    def _validate_plugin_source(source_path: Path) -> None:
        source = source_path.read_text(encoding="utf-8", errors="strict")
        tree = ast.parse(source, filename=str(source_path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            function_name = getattr(node.func, "id", "")
            attribute_name = getattr(node.func, "attr", "")
            if function_name in {"eval", "exec"}:
                raise PermissionError(
                    f"disallowed dynamic execution call: {function_name}"
                )
            if attribute_name in {"system", "popen", "spawn"}:
                raise PermissionError(
                    f"disallowed process execution call: {attribute_name}"
                )

    def _load_module(self, source_path: Path) -> ModuleType:
        built_in_dir = Path(__file__).resolve().parents[1] / "plugins"
        resolved_source = source_path.resolve()
        if resolved_source.parent == built_in_dir.resolve():
            module_name = f"yolov8.plugins.{resolved_source.stem}"
            module = importlib.import_module(module_name)
            return importlib.reload(module)
        if (
            resolved_source.name == "__init__.py"
            and resolved_source.parent.parent == built_in_dir.resolve()
        ):
            module_name = f"yolov8.plugins.{resolved_source.parent.name}"
            module = importlib.import_module(module_name)
            return importlib.reload(module)

        logical_name = (
            resolved_source.parent.name
            if resolved_source.name == "__init__.py"
            else resolved_source.stem
        )
        digest = hashlib.sha256(str(resolved_source).encode("utf-8")).hexdigest()[:12]
        module_name = f"_yolov8_runtime_plugin_{logical_name}_{digest}"
        package_locations = (
            [str(resolved_source.parent)]
            if resolved_source.name == "__init__.py"
            else None
        )
        spec = importlib.util.spec_from_file_location(
            module_name,
            resolved_source,
            submodule_search_locations=package_locations,
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot create module spec for {resolved_source}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(module_name, None)
            raise
        return module

    def _extract_plugins_from_module(self, module: ModuleType) -> list[str]:
        loaded: list[str] = []
        seen_classes: set[type] = set()
        for _, plugin_cls in inspect.getmembers(module, inspect.isclass):
            if plugin_cls in seen_classes or plugin_cls is BasePlugin:
                continue
            if plugin_cls.__module__ != module.__name__:
                continue
            try:
                is_plugin = issubclass(plugin_cls, BasePlugin)
            except TypeError:
                is_plugin = False
            if not is_plugin:
                continue

            seen_classes.add(plugin_cls)
            try:
                instance = self._instantiate_plugin(plugin_cls)
                plugin_name = self._normalize_plugin_identity(instance, plugin_cls)
                self.unload_plugin(plugin_name)
                on_load = getattr(instance, "on_load", None)
                if callable(on_load):
                    on_load()
                self.plugins[plugin_name] = instance
                if callable(getattr(instance, "process_frame", None)):
                    self.detection_hooks.append(instance)
                if callable(getattr(instance, "setup_ui", None)):
                    self.ui_plugins.append(instance)
                loaded.append(plugin_name)
                self.logger.info(
                    "Plugin loaded: %s v%s",
                    plugin_name,
                    getattr(instance, "version", "1.0.0"),
                )
            except Exception as exc:
                self.logger.error(
                    "Error instantiating plugin class %s: %s",
                    plugin_cls.__name__,
                    exc,
                )
        return loaded

    def _instantiate_plugin(self, plugin_cls: type[BasePlugin]) -> BasePlugin:
        signature = inspect.signature(plugin_cls)
        parameters = signature.parameters
        accepts_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        if self.cfg is not None and ("cfg" in parameters or accepts_kwargs):
            return plugin_cls(cfg=self.cfg)

        required_positionals = [
            parameter
            for parameter in parameters.values()
            if parameter.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
            and parameter.default is inspect.Parameter.empty
        ]
        if self.cfg is not None and len(required_positionals) == 1:
            return plugin_cls(self.cfg)
        return plugin_cls()

    @staticmethod
    def _normalize_plugin_identity(
        instance: BasePlugin,
        plugin_cls: type[BasePlugin],
    ) -> str:
        plugin_name = getattr(instance, "name", None)
        if not isinstance(plugin_name, str) or not plugin_name.strip():
            plugin_name = str(getattr(plugin_cls, "name", "") or plugin_cls.__name__)
            setattr(instance, "name", plugin_name)
        if not hasattr(instance, "version"):
            setattr(instance, "version", str(getattr(plugin_cls, "version", "1.0.0")))
        return plugin_name.strip()

    def unload_plugin(self, name: str) -> bool:
        """Unload one plugin and invoke exactly one terminal lifecycle hook."""
        instance = self.plugins.pop(name, None)
        if instance is None:
            return False

        self.detection_hooks = [
            hook for hook in self.detection_hooks if hook is not instance
        ]
        self.ui_plugins = [plugin for plugin in self.ui_plugins if plugin is not instance]
        try:
            on_unload = getattr(instance, "on_unload", None)
            if callable(on_unload):
                on_unload()
            else:
                stop = getattr(instance, "stop", None)
                if callable(stop):
                    stop()
            self.logger.info("Plugin unloaded: %s", name)
        except Exception as exc:
            self.logger.error("Error unloading plugin %s: %s", name, exc)
        return True

    def enable_all(self) -> list[str]:
        """Enable every loaded plugin and return successfully enabled names."""
        enabled: list[str] = []
        for name, instance in self.plugins.items():
            try:
                on_enable = getattr(instance, "on_enable", None)
                if callable(on_enable):
                    on_enable()
                else:
                    start = getattr(instance, "start", None)
                    if not callable(start):
                        raise TypeError("plugin does not provide start()")
                    start()
                enabled.append(name)
            except Exception as exc:
                self.logger.error("Error enabling plugin %s: %s", name, exc)
        return enabled

    def get_enabled_detection_hooks(self) -> list[Any]:
        """Return enabled frame-processing hooks."""
        enabled_hooks: list[Any] = []
        for hook in self.detection_hooks:
            state = getattr(hook, "enabled", None)
            if state is None:
                state = getattr(hook, "is_running", False)
            if callable(state):
                state = state()
            if state:
                enabled_hooks.append(hook)
        return enabled_hooks


plugin_manager = PluginManager()


__all__ = ["PluginManager", "plugin_manager"]
