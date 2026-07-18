"""yolov8/plugins/__init__.py — 由插件智能体维护"""
import logging
from abc import ABC, abstractmethod
from typing import Optional

from yolov8.utils.common.env_config import ConfigManager

logger = logging.getLogger(__name__)


class PluginNotAvailable(RuntimeError):
    """插件依赖缺失时抛出，由调用方捕获后优雅降级"""
    pass


class BasePlugin(ABC):
    """所有插件的抽象基类"""

    def __init__(self, cfg: Optional[ConfigManager], name: str | None = None, version: str = "1.0.0") -> None:
        self.cfg = cfg
        class_attrs = type(self).__dict__
        self.name = name or str(class_attrs.get("name", type(self).__name__))
        self.version = str(class_attrs.get("version", version))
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

    @property
    def name(self) -> str:
        return self._plugin_name

    @name.setter
    def name(self, value: str) -> None:
        self._plugin_name = str(value)

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self._enabled = bool(value)

    def on_load(self) -> None:
        """核心插件管理器加载插件时调用；默认不启动重依赖。"""
        return None

    def on_enable(self) -> None:
        """核心插件管理器启用插件时调用。"""
        self.start()

    def on_disable(self) -> None:
        """核心插件管理器禁用插件时调用。"""
        self.stop()

    def on_unload(self) -> None:
        """核心插件管理器卸载插件时调用。"""
        self.stop()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()


# 2026-04-10 新增：手势/语音 → 工业指令路由器
from yolov8.plugins.gesture_command_router import CommandExecRecord, GestureCommandRouter  # noqa: E402
from yolov8.plugins.ocr_engine import OCRPlugin  # noqa: E402
from yolov8.plugins.anomaly_detector import AnomalyDetectorPlugin  # noqa: E402

__all__ = [
    "PluginNotAvailable",
    "BasePlugin",
    "GestureCommandRouter",
    "CommandExecRecord",
    "OCRPlugin",
    "AnomalyDetectorPlugin",
]
