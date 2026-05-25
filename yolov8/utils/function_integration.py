#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
功能集成模块
统一管理所有功能的GUI集成和自动部署支持
"""

from typing import Dict, List, Optional, Any, Callable
from enum import Enum

from yolov8.utils.common.standardized_logger import get_logger


class FunctionCategory(Enum):
    """功能类别"""

    TRAINING = "training"
    PREDICTION = "prediction"
    EVALUATION = "evaluation"
    DEPLOYMENT = "deployment"
    OPTIMIZATION = "optimization"
    DATA_PROCESSING = "data_processing"
    MONITORING = "monitoring"


class FunctionIntegration:
    """
    功能集成管理器
    统一管理所有功能的GUI集成和自动部署支持
    """

    def __init__(self, logger=None):
        """
        初始化功能集成管理器

        Args:
            logger: 日志记录器
        """
        self.logger = logger or get_logger(__name__)

        # 功能注册表 {function_name: function_info}
        self.functions: Dict[str, Dict[str, Any]] = {}

        # ✅ 新增：集成统计
        self._total_registrations = 0
        self._gui_calls = 0
        self._cli_calls = 0

    def register_function(
        self,
        name: str,
        category: FunctionCategory,
        cli_func: Callable,
        gui_func: Optional[Callable] = None,
        auto_deploy_supported: bool = False,
        description: str = "",
    ):
        """
        注册功能

        Args:
            name: 功能名称
            category: 功能类别
            cli_func: 命令行函数
            gui_func: GUI函数（可选）
            auto_deploy_supported: 是否支持自动部署
            description: 功能描述
        """
        self.functions[name] = {
            "category": category,
            "cli_func": cli_func,
            "gui_func": gui_func,
            "auto_deploy_supported": auto_deploy_supported,
            "description": description,
            "gui_available": gui_func is not None,
        }
        self._total_registrations += 1
        self.logger.info(f"注册功能: {name} ({category.value})")

    def call_function(self, name: str, use_gui: bool = False, **kwargs) -> Any:
        """
        调用功能

        Args:
            name: 功能名称
            use_gui: 是否使用GUI模式
            **kwargs: 函数参数

        Returns:
            函数返回值
        """
        if name not in self.functions:
            raise ValueError(f"功能未注册: {name}")

        func_info = self.functions[name]

        if use_gui:
            if not func_info["gui_available"]:
                self.logger.warning(f"功能 {name} 不支持GUI模式，使用CLI模式")
                func = func_info["cli_func"]
            else:
                func = func_info["gui_func"]
                self._gui_calls += 1
        else:
            func = func_info["cli_func"]
            self._cli_calls += 1

        return func(**kwargs)

    def get_gui_supported_functions(self) -> List[str]:
        """
        获取支持GUI的功能列表

        Returns:
            功能名称列表
        """
        return [name for name, info in self.functions.items() if info["gui_available"]]

    def get_auto_deploy_supported_functions(self) -> List[str]:
        """
        获取支持自动部署的功能列表

        Returns:
            功能名称列表
        """
        return [name for name, info in self.functions.items() if info["auto_deploy_supported"]]

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取集成统计信息

        Returns:
            统计字典
        """
        return {
            "total_registrations": self._total_registrations,
            "gui_calls": self._gui_calls,
            "cli_calls": self._cli_calls,
            "total_functions": len(self.functions),
            "gui_supported_functions": len(self.get_gui_supported_functions()),
            "auto_deploy_supported_functions": len(self.get_auto_deploy_supported_functions()),
        }

    def reset_statistics(self):
        """重置统计信息"""
        self._gui_calls = 0
        self._cli_calls = 0
        self.logger.info("功能集成统计信息已重置。")

    def __enter__(self):
        """上下文管理器入口"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        if self.logger:
            self.logger.info("功能集成管理器退出。")
        return False


def create_function_integration(logger=None) -> FunctionIntegration:
    """
    创建功能集成管理器实例

    Args:
        logger: 日志记录器

    Returns:
        FunctionIntegration实例
    """
    return FunctionIntegration(logger)
