from pathlib import Path
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
插件管理器 (Plugin Manager)
支持插件动态发现、加载与过滤挂载。
"""

import os
import sys
import importlib
import logging
from typing import List, Dict, Any, Optional
from yolov8.api.base import DetectionHook, UIPlugin
from yolov8.plugins import BasePlugin

class PluginManager:
    """插件核心调度引擎"""
    
    def __init__(self, cfg=None, plugin_dir: str = "plugins", logger: Optional[logging.Logger] = None):
        self.cfg = cfg
        # 🔴 [修复] 解决由于 Tuple 生成带来的非法路径映射导致的资源装载失忆
        # 消除 os.getcwd() 强耦合，统一从全局配置的根目录装载
        if self.cfg:
            base_dir = self.cfg.get("paths.root", os.getcwd())
        else:
            base_dir = os.getcwd()
            
        self.plugin_dir = str(Path(base_dir) / "yolov8" / plugin_dir)
        self.logger = logger or logging.getLogger(__name__)
        self.plugins: Dict[str, BasePlugin] = {}
        self.detection_hooks: List[DetectionHook] = []
        self.ui_plugins: List[UIPlugin] = []
        
        if not os.path.exists(self.plugin_dir):
            os.makedirs(self.plugin_dir)

    def discover_and_load(self):
        """扫描并动态加载插件"""
        self.logger.info(f"Scanning plugins in {self.plugin_dir}...")
        
        # 将插件目录加入系统路径
        if self.plugin_dir not in sys.path:
            sys.path.append(self.plugin_dir)
            
        for entry in os.scandir(self.plugin_dir):
            if entry.is_dir() or (entry.is_file() and entry.name.endswith(".py")):
                module_name = entry.name.replace(".py", "")
                if module_name == "__init__": continue
                
                try:
                    # 🔴 [安全沙盒] 增加防投毒机制：加载前静态检查特征
                    plugin_file_path = entry.path
                    with open(plugin_file_path, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()
                    import ast
                    try:
                        tree = ast.parse(content)
                        for node in ast.walk(tree):
                            if isinstance(node, ast.Call):
                                if getattr(node.func, "id", "") in ["eval", "exec"]:
                                    raise PermissionError("Suspicious execution pattern (eval/exec)")
                                if getattr(node.func, "attr", "") in ["system", "popen", "spawn"]:
                                    raise PermissionError("Suspicious OS process fork pattern")
                    except Exception as verify_err:
                        self.logger.error(f"Plugin AST validation failed for {entry.name}: {verify_err}")
                        continue
                        
                    module = importlib.import_module(module_name)
                    importlib.reload(module) # 支持热重载
                    
                    self._extract_plugins_from_module(module)
                except Exception as e:
                    self.logger.error(f"Failed to load plugin module {module_name}: {e}")

    def _extract_plugins_from_module(self, module: Any):
        """从模块中提取插件类实例"""
        for attr_name in dir(module):
            attr = getattr(module, attr_name)
            if isinstance(attr, type) and issubclass(attr, BasePlugin) and attr is not BasePlugin:
                try:
                    # 🔴 在替换前，安全卸载同名旧插件，解脱总线绑定
                    # 由于实例化前我们无法知道组件名，采用类名模拟防御清理
                    temp_instance = self._instantiate_plugin(attr)
                    self.unload_plugin(temp_instance.name)
                    
                    instance = temp_instance
                    instance.on_load()
                    self.plugins[instance.name] = instance
                    
                    # 分类注册
                    if hasattr(instance, "process_frame"): # Duck typing for DetectionHook
                        self.detection_hooks.append(instance)
                    if hasattr(instance, "setup_ui"):      # Duck typing for UIPlugin
                        self.ui_plugins.append(instance)
                        
                    self.logger.info(f"✓ Plugin Loaded: {instance.name} v{getattr(instance, 'version', '1.0')}")
                except Exception as e:
                    self.logger.error(f"Error instantiating plugin class {attr_name}: {e}")
                    
    def unload_plugin(self, name: str):
        """🔴 [品控注入] 安全的热卸载机制：强制触发插件销毁与清理"""
        if name in self.plugins:
            try:
                p = self.plugins[name]
                if hasattr(p, 'on_disable'): p.on_disable()
                if hasattr(p, 'on_unload'):  p.on_unload()
                
                # 从各类监听器集合中彻底拔出引用
                self.detection_hooks = [h for h in self.detection_hooks if getattr(h, 'name', '') != name]
                self.ui_plugins = [u for u in self.ui_plugins if getattr(u, 'name', '') != name]
                
                del self.plugins[name]
                self.logger.info(f"🗑️ Plugin Unloaded cleanly: {name}")
            except Exception as e:
                self.logger.error(f"Error unloading plugin {name}: {e}")

    def _instantiate_plugin(self, plugin_cls: type[BasePlugin]) -> BasePlugin:
        try:
            return plugin_cls()
        except TypeError:
            if self.cfg is not None:
                return plugin_cls(self.cfg)
            raise

    def enable_all(self):
        """启用所有插件"""
        for p in self.plugins.values():
            if hasattr(p, 'on_enable'):
                p.on_enable()

    def get_enabled_detection_hooks(self) -> List[Any]:
        """获取已启用的检测钩子"""
        return [h for h in self.detection_hooks if getattr(h, 'enabled', False)]

# 全局单例
plugin_manager = PluginManager()
