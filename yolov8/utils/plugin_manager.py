#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
插件管理器模块
提供插件系统，支持动态加载和管理插件
"""

import importlib
import logging
from typing import Dict, List, Optional, Any, Callable
from pathlib import Path
import inspect


class Plugin:
    """
    插件基类
    """

    def __init__(self, name: str, version: str = "1.0.0"):
        """
        初始化插件

        Args:
            name: 插件名称
            version: 插件版本
        """
        self.name = name
        self.version = version
        self.enabled = True

    def initialize(self, manager: Any) -> bool:
        """
        初始化插件

        Args:
            manager: 插件管理器实例

        Returns:
            是否成功
        """
        return True

    def cleanup(self):
        """清理插件资源"""
        pass

    def get_info(self) -> Dict[str, Any]:
        """
        获取插件信息

        Returns:
            插件信息字典
        """
        return {"name": self.name, "version": self.version, "enabled": self.enabled}


class PluginManager:
    """
    插件管理器
    管理插件的加载、注册和执行
    """

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        初始化插件管理器

        Args:
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        self.plugins: Dict[str, Plugin] = {}

        # ✅ 新增：插件统计
        self._total_plugins_loaded = 0
        self._total_plugins_enabled = 0
        self._total_plugins_disabled = 0
        self.plugin_dir = Path(__file__).parent.parent / "plugins"

    def discover_plugins(self) -> List[str]:
        """
        自动发现插件目录中的插件

        Returns:
            发现的插件模块名称列表
        """
        if not self.plugin_dir.exists():
            self.logger.warning(f"插件目录不存在: {self.plugin_dir}")
            return []

        discovered = []
        for path in self.plugin_dir.iterdir():
            if path.is_dir() and (path / "__init__.py").exists():
                discovered.append(path.name)
            elif path.suffix == ".py" and path.name != "__init__.py":
                discovered.append(path.stem)
        
        self.logger.info(f"发现 {len(discovered)} 个潜在插件: {discovered}")
        return discovered

    def load_all_plugins(self):
        """
        加载插件目录中的所有插件
        """
        plugin_names = self.discover_plugins()
        for name in plugin_names:
            try:
                module_path = f"yolov8.plugins.{name}"
                module = importlib.import_module(module_path)
                
                # 寻找继承自 Plugin 的类
                found_class = False
                for _, obj in inspect.getmembers(module):
                    if inspect.isclass(obj) and issubclass(obj, Plugin) and obj is not Plugin:
                        instance = obj()
                        self.register_plugin(instance)
                        found_class = True
                        break
                
                if not found_class:
                    self.logger.debug(f"模块 {name} 中未找到有效的 Plugin 子类")
            except Exception as e:
                self.logger.error(f"加载插件 {name} 失败: {e}")

    def register_plugin(self, plugin: Plugin) -> bool:
        """
        注册插件

        Args:
            plugin: 插件实例

        Returns:
            是否成功
        """
        if plugin.name in self.plugins:
            self.logger.warning(f"插件已存在: {plugin.name}")
            return False

        if plugin.initialize(self):
            self.plugins[plugin.name] = plugin
            self._total_plugins_loaded += 1
            if plugin.enabled:
                self._total_plugins_enabled += 1
            self.logger.info(f"插件已注册: {plugin.name} v{plugin.version}")
            return True
        else:
            self.logger.error(f"插件初始化失败: {plugin.name}")
            return False

    def unregister_plugin(self, name: str) -> bool:
        """
        注销插件

        Args:
            name: 插件名称

        Returns:
            是否成功
        """
        if name not in self.plugins:
            return False

        plugin = self.plugins[name]
        plugin.cleanup()
        del self.plugins[name]
        self.logger.info(f"插件已注销: {name}")
        return True

    def enable_plugin(self, name: str) -> bool:
        """
        启用插件

        Args:
            name: 插件名称

        Returns:
            是否成功
        """
        if name not in self.plugins:
            return False

        plugin = self.plugins[name]
        if plugin.enabled:
            return True

        plugin.enabled = True
        self._total_plugins_enabled += 1
        self.logger.info(f"插件已启用: {name}")
        return True

    def disable_plugin(self, name: str) -> bool:
        """
        禁用插件

        Args:
            name: 插件名称

        Returns:
            是否成功
        """
        if name not in self.plugins:
            return False

        plugin = self.plugins[name]
        if not plugin.enabled:
            return True

        plugin.enabled = False
        self._total_plugins_disabled += 1
        self.logger.info(f"插件已禁用: {name}")
        return True

    def get_plugin(self, name: str) -> Optional[Plugin]:
        """
        获取插件

        Args:
            name: 插件名称

        Returns:
            插件实例（不存在则返回None）
        """
        return self.plugins.get(name)

    def list_plugins(self, enabled_only: bool = False) -> List[str]:
        """
        列出插件

        Args:
            enabled_only: 是否只列出启用的插件

        Returns:
            插件名称列表
        """
        if enabled_only:
            return [name for name, plugin in self.plugins.items() if plugin.enabled]
        return list(self.plugins.keys())

    def call_plugin_method(self, plugin_name: str, method_name: str, *args, **kwargs) -> Any:
        """
        调用插件方法

        Args:
            plugin_name: 插件名称
            method_name: 方法名称
            *args: 位置参数
            **kwargs: 关键字参数

        Returns:
            方法返回值
        """
        plugin = self.get_plugin(plugin_name)
        if not plugin:
            raise ValueError(f"插件不存在: {plugin_name}")

        if not plugin.enabled:
            raise ValueError(f"插件已禁用: {plugin_name}")

        if not hasattr(plugin, method_name):
            raise ValueError(f"插件方法不存在: {plugin_name}.{method_name}")

        method = getattr(plugin, method_name)
        return method(*args, **kwargs)

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取插件统计信息

        Returns:
            统计字典
        """
        return {
            "total_plugins_loaded": self._total_plugins_loaded,
            "total_plugins_enabled": self._total_plugins_enabled,
            "total_plugins_disabled": self._total_plugins_disabled,
            "current_plugins": len(self.plugins),
            "enabled_plugins": len([p for p in self.plugins.values() if p.enabled]),
            "plugin_list": [p.get_info() for p in self.plugins.values()],
        }

    def reset_statistics(self):
        """重置统计信息"""
        self._total_plugins_loaded = len(self.plugins)
        self._total_plugins_enabled = len([p for p in self.plugins.values() if p.enabled])
        self._total_plugins_disabled = 0
        self.logger.info("插件管理器统计信息已重置。")

    def __enter__(self):
        """上下文管理器入口"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        # 清理所有插件
        for plugin in list(self.plugins.values()):
            plugin.cleanup()
        if self.logger:
            self.logger.info("插件管理器退出。")
        return False


def create_plugin_manager(logger: Optional[logging.Logger] = None) -> PluginManager:
    """
    创建插件管理器实例

    Args:
        logger: 日志记录器

    Returns:
        PluginManager实例
    """
    return PluginManager(logger)
