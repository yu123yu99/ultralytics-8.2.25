#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对话框工厂 (DialogFactory)

职责：维护对话框类名与类的映射，提供统一的创建入口。
约束：调用方禁止直接 import 并实例化对话框类；必须通过此工厂。
"""
from __future__ import annotations

import logging
from typing import ClassVar, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from PySide6.QtWidgets import QWidget

logger = logging.getLogger(__name__)


class DialogFactory:
    """
    对话框工厂类。

    内部注册表采用延迟导入（lazy import），避免循环依赖和不必要的启动开销。
    """

    # 映射表：对话框名称 -> (module_path, class_name)
    _REGISTRY: ClassVar[dict[str, tuple[str, str]]] = {
        "train":             ("yolov8.gui.dialogs.train_dialog",            "TrainDialog"),
        "dataset":           ("yolov8.gui.dialogs.dataset_dialog",          "DatasetDialog"),
        "batch_process":     ("yolov8.gui.dialogs.batch_process_dialog",    "BatchProcessDialog"),
        "model_marketplace": ("yolov8.gui.dialogs.model_marketplace_dialog","ModelMarketplaceDialog"),
    }

    @staticmethod
    def create_dialog(name: str, parent: Optional["QWidget"] = None, **kwargs) -> Optional[object]:
        """
        按名称创建对话框实例。

        Args:
            name:   注册表中定义的对话框名称（如 "train"、"dataset"）。
            parent: 父级窗口控件。
            **kwargs: 传递给对话框构造函数的额外关键字参数。

        Returns:
            对话框实例；若名称未注册则返回 None。
        """
        if name not in DialogFactory._REGISTRY:
            logger.warning("DialogFactory: 未知对话框名称 '%s'", name)
            return None

        module_path, class_name = DialogFactory._REGISTRY[name]
        try:
            import importlib
            module = importlib.import_module(module_path)
            cls = getattr(module, class_name)
            return cls(parent=parent, **kwargs)
        except Exception as exc:
            logger.error("DialogFactory: 创建 '%s' 失败 — %s", name, exc, exc_info=True)
            return None

    @staticmethod
    def register(name: str, module_path: str, class_name: str) -> None:
        """
        向注册表中动态注册新的对话框类型。

        Args:
            name:        对话框标识符。
            module_path: 对话框类所在的完整模块路径。
            class_name:  对话框类名。
        """
        DialogFactory._REGISTRY[name] = (module_path, class_name)
