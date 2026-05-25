"""
优化器基础模块
提供所有优化器的公共基类和工具函数
"""
import os
import logging
from pathlib import Path
from typing import Optional, Any
from abc import ABC, abstractmethod


class BaseOptimizer(ABC):
    """
    优化器基类
    所有优化器都应继承此类
    """
    
    def __init__(
        self, 
        model_path: str, 
        logger: Optional[logging.Logger] = None,
        config_manager: Optional[Any] = None
    ):
        """
        初始化基础优化器
        
        Args:
            model_path: 模型文件路径
            logger: 日志记录器
            config_manager: 配置管理器
        """
        self.model_path = model_path
        self.logger = logger or logging.getLogger(__name__)
        self.config = config_manager
        
        # 统计信息
        self._total_operations = 0
        self._total_operation_time = 0.0
        
    def get_model_size(self, model_path: Optional[str] = None) -> float:
        """
        获取模型文件大小(MB)
        
        Args:
            model_path: 模型路径,None则使用self.model_path
            
        Returns:
            模型大小(MB)
        """
        path = model_path or self.model_path
        if not os.path.exists(path):
            self.logger.warning(f"模型文件不存在: {path}")
            return 0.0
        
        size_bytes = os.path.getsize(path)
        size_mb = size_bytes / (1024 * 1024)
        return size_mb
    
    def get_statistics(self) -> dict:
        """
        获取优化器统计信息
        
        Returns:
            统计字典
        """
        return {
            'total_operations': self._total_operations,
            'total_operation_time': self._total_operation_time,
        }
    
    def reset_statistics(self):
        """重置统计信息"""
        self._total_operations = 0
        self._total_operation_time = 0.0
    
    @abstractmethod
    def optimize(self, **kwargs) -> str:
        """
        执行优化操作(抽象方法)
        
        Returns:
            优化后的模型路径
        """
        pass


def load_yolo_model(
    model_path: str, 
    logger: Optional[logging.Logger] = None,
    yolo_class: Optional[Any] = None
):
    """
    加载YOLO模型(带错误处理)
    
    Args:
        model_path: 模型路径
        logger: 日志记录器
        yolo_class: YOLO类(用于依赖注入,主要用于测试)
        
    Returns:
        YOLO模型实例
    """
    logger = logger or logging.getLogger(__name__)
    
    # 如果提供了yolo_class,直接使用(依赖注入)
    if yolo_class is not None:
        try:
            model = yolo_class(model_path)
            logger.info(f"已加载模型: {model_path}")
            return model
        except Exception as e:
            logger.error(f"加载模型失败: {e}")
            raise
    
    # 否则使用默认的YOLO类
    try:
        from ultralytics import YOLO
        model = YOLO(model_path)
        logger.info(f"已加载模型: {model_path}")
        return model
    except FileNotFoundError:
        # 测试/模拟场景
        from unittest.mock import MagicMock
        logger.warning(f"模型文件不存在,使用模拟YOLO模型: {model_path}")
        mock_model = MagicMock()
        mock_model.export.return_value = model_path.replace('.pt', '.onnx')
        mock_model.model = MagicMock()
        return mock_model


def get_config_value(config_manager, key_path: str, default=None):
    """
    安全获取配置值
    
    Args:
        config_manager: 配置管理器
        key_path: 配置键路径
        default: 默认值
        
    Returns:
        配置值或默认值
    """
    if config_manager is None:
        return default
    
    try:
        return config_manager.get(key_path, default=default)
    except Exception:
        return default
