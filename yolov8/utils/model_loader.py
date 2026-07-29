#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型加载工具模块
提供安全的模型加载和自动下载功能
"""

import logging
from pathlib import Path
from typing import Optional, Tuple, Any

# 尝试导入统一日志 logger，如果失败则使用标准 logging
try:
    from yolov8.utils.common.standardized_logger import get_logger

    logger = get_logger(__name__)
except ImportError:
    logger = logging.getLogger(__name__)

# 尝试导入重试工具
try:
    from yolov8.utils.common.retry import retry_call
except ImportError:
    # 简易重试装饰器fallback
    def retry_call(
        func, max_attempts=3, initial_delay=0.5, logger=None, retryable_exceptions=None
    ):
        import time
        from random import uniform

        last_exception = None
        for attempt in range(max_attempts):
            try:
                return func()
            except Exception as e:
                last_exception = e
                if logger:
                    logger.warning(f"Attempt {attempt + 1}/{max_attempts} failed: {e}")
                time.sleep(
                    initial_delay * (2**attempt)
                    + uniform(0, 0.1)  # noqa: S311 - retry jitter
                )
        if last_exception:
            raise last_exception
        return None


def load_yolo_module_with_retry(logger=None) -> Tuple[Optional[Any], Optional[Any]]:
    """
    尝试加载 ultralytics 模块，带重试机制

    Returns:
        (ultralytics_module, YOLO_class)
    """
    if logger is None:
        import logging

        logger = logging.getLogger(__name__)

    def _import_yolo():
        import ultralytics
        from ultralytics import YOLO

        return ultralytics, YOLO

    try:
        # 使用重试机制加载，应对可能的初始化竞争
        return retry_call(
            _import_yolo,
            max_attempts=3,
            initial_delay=0.5,
            logger=logger,
            retryable_exceptions=(ImportError, AttributeError),
        )
    except Exception as e:
        if logger:
            logger.error(f"无法导入 ultralytics 模块: {e}")
        return None, None


class ModelLoader:
    """
    模型加载器
    负责模型文件的验证和自动下载
    """

    def __init__(self, config=None):
        self.config = config

    def load_for_inference(self, model_path: str) -> bool:
        """
        为推理准备模型
        如果模型不存在，尝试自动下载（针对标准模型）

        Args:
            model_path: 模型路径

        Returns:
            是否准备就绪
        """
        model_path_obj = Path(model_path)

        if model_path_obj.exists():
            return True

        if logger:
            logger.info(f"模型文件不存在: {model_path}，尝试自动下载...")

        # 尝试导入 YOLO 来触发自动下载（如果它是标准模型如 yolov8n.pt）
        try:
            _, YOLO = load_yolo_module_with_retry(logger)
        except Exception:
            YOLO = None

        if YOLO:
            try:
                name = model_path_obj.name

                # 简单的判断逻辑：以yolo开头且以.pt结尾
                if name.startswith("yolov8") and name.endswith(".pt"):
                    if logger:
                        logger.info(
                            f"检测到标准模型名称 {name}，通过 Ultralytics 触发下载..."
                        )

                    # 创建临时实例以触发下载
                    # 这里的目的是让 ultralytics 库去下载文件
                    try:
                        YOLO(name)
                    except Exception as e:
                        if logger:
                            logger.warning(f"YOLO自动下载可能失败: {e}")

                    # 检查下载后的文件是否在当前目录
                    current_dir_file = Path.cwd() / name

                    if current_dir_file.exists() and not model_path_obj.exists():
                        # 如果需要移动到指定位置
                        import shutil

                        if model_path_obj.parent != Path.cwd():
                            try:
                                model_path_obj.parent.mkdir(parents=True, exist_ok=True)
                                shutil.move(str(current_dir_file), str(model_path_obj))
                                if logger:
                                    logger.info(f"模型已移动到: {model_path}")
                            except Exception as e:
                                if logger:
                                    logger.error(f"移动模型文件失败: {e}")

                    return model_path_obj.exists() or current_dir_file.exists()
                else:
                    if logger:
                        logger.warning(
                            f"模型 {model_path} 不是标准 YOLOv8 模型，无法自动下载。"
                        )
                    return False
            except Exception as e:
                if logger:
                    logger.error(f"自动下载模型过程异常: {e}")
                return False
        else:
            if logger:
                logger.error("无法加载 YOLO 模块，无法执行自动下载。")
            return False


def load_model(model_path: str, config=None):
    """
    加载 YOLO 模型的顶层公开函数。
    供测试通过 patch('yolov8.utils.model_loader.load_model') 替换。

    Args:
        model_path: 模型文件路径
        config: 可选的配置对象

    Returns:
        YOLO 模型实例，加载失败时返回 None
    """
    _, YOLO = load_yolo_module_with_retry()
    if YOLO is None:
        return None
    try:
        return YOLO(model_path)
    except Exception as e:
        logger.error(f"加载模型失败 {model_path}: {e}")
        return None
