#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置热重载系统 (Config Hot Reload)
监听配置文件变化并自动重新加载配置
"""

import time
import threading
import logging
from pathlib import Path
from typing import Callable, Optional, Dict, Any
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler, FileModifiedEvent
import hashlib

logger = logging.getLogger(__name__)

class ConfigFileHandler(FileSystemEventHandler):
    """配置文件变更处理器"""
    
    def __init__(self, config_path: Path, reload_callback: Callable):
        """
        初始化配置文件处理器
        Args:
            config_path: 配置文件路径
            reload_callback: 重载回调函数
        """
        self.config_path = config_path.resolve()
        self.reload_callback = reload_callback
        self.last_hash = self._calculate_hash()
        self.debounce_time = 0.5  # 防抖时间（秒）
        self.last_reload_time = 0
    
    def _calculate_hash(self) -> str:
        """计算配置文件hash"""
        if not self.config_path.exists():
            return ""
        
        with open(self.config_path, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    
    def on_modified(self, event):
        """文件修改事件处理"""
        # 只处理配置文件的修改事件
        if not isinstance(event, FileModifiedEvent):
            return
        
        modified_path = Path(event.src_path).resolve()
        if modified_path != self.config_path:
            return
        
        # 防抖：避免短时间内重复重载
        current_time = time.time()
        if current_time - self.last_reload_time < self.debounce_time:
            return
        
       # 检查文件内容是否真的变化
        new_hash = self._calculate_hash()
        if new_hash == self.last_hash:
            return
        
        logger.info("Detected config file change: %s", self.config_path)
        
        try:
            # 调用重载回调
            reload_result = self.reload_callback()
            if reload_result is False:
                logger.warning("Config reload rejected by callback: %s", self.config_path)
                return
            self.last_hash = new_hash
            self.last_reload_time = current_time
            logger.info("Config reloaded successfully")
        except Exception as e:
            logger.debug("Config reload callback failed: %s", e, exc_info=True)

class ConfigHotReload:
    """配置热重载管理器"""
    
    def __init__(self, config_path: str, reload_callback: Callable, 
                 auto_start: bool = True, validation_func: Optional[Callable] = None):
        """
        初始化配置热重载系统
        Args:
            config_path: 配置文件路径
            reload_callback: 配置重载回调函数
            auto_start: 是否自动启动监听
            validation_func: 配置验证函数（可选）
        """
        self.config_path = Path(config_path)
        self.reload_callback = reload_callback
        self.validation_func = validation_func
        
        # 创建文件系统监听器
        self.event_handler = ConfigFileHandler(self.config_path, self._reload_with_validation)
        self.observer = Observer()
        
        # 监听配置文件所在目录
        if self.config_path.exists():
            watch_dir = self.config_path.parent
            self.observer.schedule(self.event_handler, str(watch_dir), recursive=False)
        
        self.is_running = False
        
        if auto_start:
            self.start()
    
    def _reload_with_validation(self):
        """带验证的重载"""
        # 如果提供了验证函数，先验证配置
        if self.validation_func:
            try:
                if not self.validation_func(self.config_path):
                    logger.warning("Config validation failed; keeping previous configuration")
                    return False
            except Exception as e:
                logger.debug("Config validation raised an exception: %s", e, exc_info=True)
                return False
        
        # 调用用户的重载回调
        self.reload_callback()
        return True
    
    def start(self):
        """启动热重载监听"""
        if self.is_running:
            logger.info("Config hot reload is already running")
            return
        
        if not self.config_path.exists():
            logger.warning("Config file does not exist: %s", self.config_path)
            return
        
        self.observer.start()
        self.is_running = True
        logger.info("Config hot reload started for: %s", self.config_path)
    
    def stop(self):
        """停止热重载监听"""
        if not self.is_running:
            return
        
        self.observer.stop()
        self.observer.join()
        self.is_running = False
        logger.info("Config hot reload stopped")
    
    def __enter__(self):
        """上下文管理器入口"""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.stop()
        return False

# 使用示例
def example_reload_callback():
    """示例：重载配置的回调函数"""
    from yolov8.utils.common_init import init_common_modules
    
    # 重新初始化配置
    config, logger, path_helper = init_common_modules()
    
    logger.info("Config reloaded")
    logger.info("  training.epochs: %s", config.get('training.epochs', default=100))
    logger.info("  training.batch: %s", config.get('training.batch', default=16))
    logger.info("  training.learning_rate: %s", config.get('training.learning_rate', default=0.01))

def validate_config(config_path: Path) -> bool:
    """
    示例：验证配置文件
    Args:
        config_path: 配置文件路径
    Returns:
        配置是否有效
    """
    try:
        import yaml
        with open(config_path, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f)
        
        # 检查必要的配置项
        required_keys = ['training', 'model']
        for key in required_keys:
            if key not in config_data:
                logger.warning("Required config key missing: %s", key)
                return False
        
        return True
    except Exception as e:
        logger.debug("Config file parse failed: %s", e, exc_info=True)
        return False

if __name__ == '__main__':
    # 使用示例
    import sys
    from pathlib import Path
    
    # 配置文件路径
    config_file = Path(__file__).resolve().parents[2] / "config.yaml"
    
    # 创建热重载管理器
    hot_reload = ConfigHotReload(
        config_path=config_file,
        reload_callback=example_reload_callback,
        validation_func=validate_config,
        auto_start=True
    )
    
    print("配置热重载系统已启动")
    print("修改配置文件将自动触发重载")
    print("按 Ctrl+C 退出\n")
    
    try:
        # 保持程序运行
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n正在停止...")
        hot_reload.stop()
        print("已退出")
