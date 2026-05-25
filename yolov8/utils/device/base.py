"""
设备检测基础模块
提供所有设备检测器的公共基类和接口
"""
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional


class BaseDeviceDetector(ABC):
    """
    设备检测器基类
    所有专门的设备检测器都应继承此类
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        初始化设备检测器
        
        Args:
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        self._detection_cache = {}
    
    @abstractmethod
    def is_this_device(self) -> bool:
        """
        检测是否为此类型设备(抽象方法)
        
        Returns:
            是否为此类型设备
        """
        pass
    
    @abstractmethod
    def get_device_info(self) -> Dict[str, Any]:
        """
        获取设备详细信息(抽象方法)
        
        Returns:
            设备信息字典
        """
        pass
    
    def get_recommended_config(self) -> Dict[str, Any]:
        """
        获取推荐配置(可选实现)
        
        Returns:
            推荐配置字典
        """
        return {}
    
    def clear_cache(self):
        """清除检测缓存"""
        self._detection_cache.clear()
