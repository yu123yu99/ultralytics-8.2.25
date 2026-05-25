"""yolov8/plugins/__init__.py — 由插件智能体维护"""
from abc import ABC, abstractmethod
from yolov8.utils.common.env_config import ConfigManager
import logging

logger = logging.getLogger(__name__)


class PluginNotAvailable(RuntimeError):
    """插件依赖缺失时抛出，由调用方捕获后优雅降级"""
    pass


class BasePlugin(ABC):
    """所有插件的抽象基类"""

    def __init__(self, cfg: ConfigManager) -> None:
        self.cfg = cfg
        self._enabled = False

    @abstractmethod
    def start(self) -> None:
        """启动插件（加载依赖、初始化资源）"""
        pass

    @abstractmethod
    def stop(self) -> None:
        """停止插件（释放资源）"""
        pass

    @property
    def is_running(self) -> bool:
        return self._enabled

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()


# 2026-04-10 新增：手势/语音 → 工业指令路由器
from yolov8.plugins.gesture_command_router import GestureCommandRouter, CommandExecRecord

__all__ = [
    "PluginNotAvailable",
    "BasePlugin",
    "GestureCommandRouter",
    "CommandExecRecord",
]
