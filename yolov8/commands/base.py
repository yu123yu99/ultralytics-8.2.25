"""Base abstractions for YOLOv8 CLI commands."""

from __future__ import annotations

import argparse
import inspect
import logging
from abc import ABC, abstractmethod
from typing import Any

from yolov8.utils.config import get_config


logger = logging.getLogger(__name__)


class BaseCommand(ABC):
    """所有 CLI 命令的基类，统一处理配置、参数校验和执行钩子。"""

    def __init__(self, cfg_path: str = "config.yaml") -> None:
        self.cfg = get_config(cfg_path)

    @classmethod
    @abstractmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        """子类实现：向 parser 注册命令特有参数。"""

    @abstractmethod
    def execute(self, args: argparse.Namespace | None = None, **kwargs: Any) -> Any:
        """子类实现：执行命令主体。"""

    def validate_args(self, **kwargs: Any) -> bool:
        """旧版兼容钩子：默认接受所有参数。"""
        return True

    def pre_execute(self, **kwargs: Any) -> None:
        """旧版兼容钩子：执行前预处理。"""
        del kwargs
        return None

    def post_execute(self, result: Any, **kwargs: Any) -> Any:
        """旧版兼容钩子：执行后处理。"""
        return result

    def _normalize_exit_code(self, result: Any) -> int:
        if isinstance(result, bool):
            return 0 if result else 1
        if isinstance(result, int):
            return result
        return 0

    def _execute_accepts_positional_args(self) -> bool:
        signature = inspect.signature(self.execute)
        return any(
            parameter.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
            for parameter in signature.parameters.values()
        )

    def _invoke_execute(self, args: argparse.Namespace | None, payload: dict[str, Any]) -> Any:
        if args is not None and self._execute_accepts_positional_args():
            return self.execute(args)
        return self.execute(**payload)

    def run(self, argv: list[str] | None = None, **kwargs: Any) -> int:
        """统一入口：支持 argparse 调用和旧版 kwargs 调用。"""
        # 强行注入统一初始化规范，以同步配置和日志环境
        try:
            from yolov8.utils.common_init import init_common_modules
            init_common_modules()
        except Exception as e:
            logger.warning(f"指令统一初始化失败，将降级到缺省环境: {e}")

        try:
            if kwargs:
                if not self.validate_args(**kwargs):
                    return 1
                self.pre_execute(**kwargs)
                result = self._invoke_execute(None, dict(kwargs))
                result = self.post_execute(result, **kwargs)
                return self._normalize_exit_code(result)

            parser = argparse.ArgumentParser(description=self.__class__.__doc__)
            self.add_arguments(parser)
            args = parser.parse_args(argv)
            payload = vars(args)

            if not self.validate_args(**payload):
                return 1

            self.pre_execute(**payload)
            result = self._invoke_execute(args, payload)
            result = self.post_execute(result, **payload)
            return self._normalize_exit_code(result)
        except KeyboardInterrupt:
            logger.info("用户手动中断操作")
            return 130
        except Exception as exc:
            logger.error("命令执行失败: %s", exc, exc_info=True)
            return 1
