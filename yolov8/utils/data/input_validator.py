#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
输入验证与安全模块
提供文件路径、图像文件、输入数据的验证和安全检查
"""

import os
import hashlib
from pathlib import Path
from typing import Optional, List, Tuple, Union, Dict, Any
import logging
import cv2
import numpy as np

from yolov8.utils.data.image_extensions import (
    get_configured_image_extensions,
    iter_image_files,
)

# 尝试导入python-magic（可选）
try:
    import magic

    MAGIC_AVAILABLE = True
except ImportError:
    MAGIC_AVAILABLE = False
    magic = None


class InputValidator:
    """
    输入验证器
    提供各种输入验证和安全检查功能
    """

    # 允许的图像扩展名
    ALLOWED_IMAGE_EXTENSIONS = frozenset(get_configured_image_extensions())

    # 允许的视频扩展名
    ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm"}

    # 最大文件大小（100MB）
    MAX_FILE_SIZE = 100 * 1024 * 1024

    # 最大图像尺寸（10000x10000）
    MAX_IMAGE_DIMENSION = 10000

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        初始化验证器

        Args:
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        self._magic = None
        self._allowed_image_extensions = frozenset(get_configured_image_extensions())

        # ✅ 新增：验证统计
        self._total_validations = 0
        self._successful_validations = 0
        self._failed_validations = 0
        self._validation_by_type = {}

        # 尝试初始化python-magic
        if MAGIC_AVAILABLE:
            try:
                self._magic = magic.Magic(mime=True)
            except Exception as e:
                self.logger.debug(f"python-magic初始化失败: {e}，使用备用验证方法")
        else:
            self.logger.debug("python-magic不可用，使用备用验证方法")

    def _update_validation_stats(self, validation_type: str, success: bool):
        """
        更新验证统计信息（增强版：新增功能）

        Args:
            validation_type: 验证类型（path, image, video等）
            success: 是否成功
        """
        self._total_validations += 1
        if success:
            self._successful_validations += 1
        else:
            self._failed_validations += 1

        if validation_type not in self._validation_by_type:
            self._validation_by_type[validation_type] = {"total": 0, "success": 0, "fail": 0}

        self._validation_by_type[validation_type]["total"] += 1
        if success:
            self._validation_by_type[validation_type]["success"] += 1
        else:
            self._validation_by_type[validation_type]["fail"] += 1

    def validate_path(
        self,
        path: Union[str, Path],
        base_dir: Optional[Union[str, Path]] = None,
        must_exist: bool = True,
        must_be_file: bool = False,
        must_be_dir: bool = False,
    ) -> Tuple[bool, str]:
        """
        验证文件路径安全性

        Args:
            path: 要验证的路径
            base_dir: 基础目录（用于防止路径遍历）
            must_exist: 路径必须存在
            must_be_file: 必须是文件
            must_be_dir: 必须是目录

        Returns:
            (是否有效, 错误消息)
        """
        try:
            path_obj = Path(path).resolve()

            # 检查路径遍历攻击
            if base_dir:
                base_dir_obj = Path(base_dir).resolve()
                try:
                    path_obj.relative_to(base_dir_obj)
                except ValueError:
                    self._update_validation_stats("path", False)
                    return False, f"路径不在允许的目录内: {path}"

            # 检查路径是否存在
            if must_exist and not path_obj.exists():
                self._update_validation_stats("path", False)
                return False, f"路径不存在: {path}"

            # 检查是否为文件
            if must_be_file and not path_obj.is_file():
                self._update_validation_stats("path", False)
                return False, f"路径不是文件: {path}"

            # 检查是否为目录
            if must_be_dir and not path_obj.is_dir():
                self._update_validation_stats("path", False)
                return False, f"路径不是目录: {path}"

            # 检查路径中是否包含危险字符
            path_str = str(path_obj)
            dangerous_chars = ["\x00", "\r", "\n"]
            for char in dangerous_chars:
                if char in path_str:
                    self._update_validation_stats("path", False)
                    return False, f"路径包含危险字符: {char}"

            self._update_validation_stats("path", True)
            return True, ""

        except Exception as e:
            self._update_validation_stats("path", False)
            return False, f"路径验证失败: {e}"

    def validate_image_file(
        self,
        image_path: Union[str, Path],
        check_size: bool = True,
        check_format: bool = True,
        max_size: Optional[int] = None,
    ) -> Tuple[bool, str]:
        """
        验证图像文件

        Args:
            image_path: 图像路径
            check_size: 是否检查文件大小
            check_format: 是否检查文件格式
            max_size: 最大文件大小（字节）

        Returns:
            (是否有效, 错误消息)
        """
        # 验证路径
        is_valid, error = self.validate_path(image_path, must_exist=True, must_be_file=True)
        if not is_valid:
            self._update_validation_stats("image", False)
            return False, error

        image_path = Path(image_path)
        max_size = max_size or self.MAX_FILE_SIZE

        # 检查扩展名
        if check_format and image_path.suffix.lower() not in self._allowed_image_extensions:
            self._update_validation_stats("image", False)
            return False, f"不支持的图像格式: {image_path.suffix}"

        # 检查文件大小
        if check_size:
            file_size = image_path.stat().st_size
            if file_size > max_size:
                self._update_validation_stats("image", False)
                return False, f"文件过大: {file_size} 字节（最大: {max_size} 字节）"
            if file_size == 0:
                self._update_validation_stats("image", False)
                return False, "文件为空"

        # 尝试读取图像验证格式
        try:
            img = cv2.imread(str(image_path))
            if img is None:
                self._update_validation_stats("image", False)
                return False, "无法读取图像文件，可能已损坏"

            # 检查图像尺寸
            h, w = img.shape[:2]
            if h > self.MAX_IMAGE_DIMENSION or w > self.MAX_IMAGE_DIMENSION:
                self._update_validation_stats("image", False)
                return False, f"图像尺寸过大: {w}x{h}（最大: {self.MAX_IMAGE_DIMENSION}x{self.MAX_IMAGE_DIMENSION}）"

            if h == 0 or w == 0:
                self._update_validation_stats("image", False)
                return False, "图像尺寸无效"

        except Exception as e:
            self._update_validation_stats("image", False)
            return False, f"图像验证失败: {e}"

        # ✅ 新增：安全检查 - 检测恶意文件
        try:
            if self._magic:
                mime_type = self._magic.from_file(str(image_path))
                # 检查MIME类型是否匹配
                if not mime_type.startswith("image/"):
                    self._update_validation_stats("image", False)
                    return False, f"文件MIME类型不匹配: {mime_type}"
        except Exception:
            # MIME检查失败不影响验证
            pass

        # ✅ 新增：检查图像是否包含异常数据
        try:
            # 检查图像是否包含异常大的值（可能的恶意数据）
            if np.max(img) > 255 or np.min(img) < 0:
                self._update_validation_stats("image", False)
                return False, "图像数据异常（超出正常范围）"
        except Exception as _e:
            self.logger.debug("Image range validation skipped: %s", _e, exc_info=True)
        self._update_validation_stats("image", True)
        return True, ""

    def validate_video_file(
        self,
        video_path: Union[str, Path],
        check_size: bool = True,
        check_format: bool = True,
        max_size: Optional[int] = None,
    ) -> Tuple[bool, str]:
        """
        验证视频文件

        Args:
            video_path: 视频路径
            check_size: 是否检查文件大小
            check_format: 是否检查文件格式
            max_size: 最大文件大小（字节）

        Returns:
            (是否有效, 错误消息)
        """
        # 验证路径
        is_valid, error = self.validate_path(video_path, must_exist=True, must_be_file=True)
        if not is_valid:
            self._update_validation_stats("video", False)
            return False, error

        video_path = Path(video_path)
        max_size = max_size or (self.MAX_FILE_SIZE * 10)  # 视频允许更大

        # 检查扩展名
        if check_format and video_path.suffix.lower() not in self.ALLOWED_VIDEO_EXTENSIONS:
            self._update_validation_stats("video", False)
            return False, f"不支持的视频格式: {video_path.suffix}"

        # 检查文件大小
        if check_size:
            file_size = video_path.stat().st_size
            if file_size > max_size:
                self._update_validation_stats("video", False)
                return False, f"文件过大: {file_size} 字节（最大: {max_size} 字节）"
            if file_size == 0:
                self._update_validation_stats("video", False)
                return False, "文件为空"

        # 尝试打开视频验证
        try:
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                self._update_validation_stats("video", False)
                return False, "无法打开视频文件，可能已损坏"

            # 检查是否有帧
            ret, _ = cap.read()
            cap.release()
            if not ret:
                self._update_validation_stats("video", False)
                return False, "视频文件没有有效帧"

        except Exception as e:
            self._update_validation_stats("video", False)
            return False, f"视频验证失败: {e}"

        self._update_validation_stats("video", True)
        return True, ""

    def validate_model_path(
        self, model_path: Union[str, Path], allowed_extensions: Optional[List[str]] = None
    ) -> Tuple[bool, str]:
        """
        验证模型文件路径

        Args:
            model_path: 模型路径
            allowed_extensions: 允许的扩展名列表

        Returns:
            (是否有效, 错误消息)
        """
        if allowed_extensions is None:
            allowed_extensions = [".pt", ".onnx", ".engine", ".tflite", ".mlmodel"]

        # 验证路径
        is_valid, error = self.validate_path(model_path, must_exist=True, must_be_file=True)
        if not is_valid:
            return False, error

        model_path = Path(model_path)

        # 检查扩展名
        # ✅ 性能优化：使用set替代list，避免列表推导式
        allowed_extensions_lower = {ext.lower() for ext in allowed_extensions}
        if model_path.suffix.lower() not in allowed_extensions_lower:
            return False, f"不支持的模型格式: {model_path.suffix}"

        # 检查文件大小
        file_size = model_path.stat().st_size
        if file_size == 0:
            return False, "模型文件为空"

        return True, ""

    def sanitize_filename(self, filename: str) -> str:
        """
        清理文件名，移除危险字符

        Args:
            filename: 原始文件名

        Returns:
            清理后的文件名
        """
        # 移除路径分隔符和危险字符
        dangerous_chars = ["/", "\\", "..", "\x00", "\r", "\n", "<", ">", ":", '"', "|", "?", "*"]
        sanitized = filename
        for char in dangerous_chars:
            sanitized = sanitized.replace(char, "_")

        # 移除首尾空格和点
        sanitized = sanitized.strip(" .")

        return sanitized

    # ✅ 新增：数据清理
    def sanitize_data(self, data: Any, data_type: str = "string") -> Any:
        """
        清理数据，移除危险内容

        Args:
            data: 要清理的数据
            data_type: 数据类型（'string', 'dict', 'list'）

        Returns:
            清理后的数据
        """
        if data_type == "string" and isinstance(data, str):
            # 移除控制字符
            import re

            data = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", data)
            # 移除HTML标签
            data = re.sub(r"<[^>]+>", "", data)
            # 移除SQL注入尝试
            sql_keywords = ["DROP", "DELETE", "INSERT", "UPDATE", "SELECT", "UNION"]
            for keyword in sql_keywords:
                data = re.sub(re.escape(keyword), "", data, flags=re.IGNORECASE)
            return data.strip()

        elif data_type == "dict" and isinstance(data, dict):
            return {
                k: self.sanitize_data(v, "string" if isinstance(v, str) else type(v).__name__) for k, v in data.items()
            }

        elif data_type == "list" and isinstance(data, list):
            return [
                self.sanitize_data(item, "string" if isinstance(item, str) else type(item).__name__) for item in data
            ]

        return data

    def validate_image_data(self, image_data: np.ndarray) -> Tuple[bool, str]:
        """
        验证图像数据（numpy数组）

        Args:
            image_data: 图像数据数组

        Returns:
            (是否有效, 错误消息)
        """
        if not isinstance(image_data, np.ndarray):
            return False, "图像数据必须是numpy数组"

        if image_data.size == 0:
            return False, "图像数据为空"

        if len(image_data.shape) < 2:
            return False, "图像数据维度不足"

        h, w = image_data.shape[:2]
        if h == 0 or w == 0:
            return False, "图像尺寸无效"

        if h > self.MAX_IMAGE_DIMENSION or w > self.MAX_IMAGE_DIMENSION:
            return False, f"图像尺寸过大: {w}x{h}"

        return True, ""

    def validate_dataset_structure(
        self,
        images_dir: Union[str, Path],
        labels_dir: Union[str, Path],
        classes_file: Optional[Union[str, Path]] = None,
    ) -> Tuple[bool, List[str]]:
        """
        验证数据集结构（增强版：新增功能）

        Args:
            images_dir: 图像目录
            labels_dir: 标签目录
            classes_file: 类别文件路径（可选）

        Returns:
            (是否有效, 错误消息列表)
        """
        errors = []
        images_dir = Path(images_dir)
        labels_dir = Path(labels_dir)

        # 检查目录是否存在
        if not images_dir.exists():
            errors.append(f"图像目录不存在: {images_dir}")
        if not labels_dir.exists():
            errors.append(f"标签目录不存在: {labels_dir}")

        if errors:
            return False, errors

        # 检查图像和标签文件匹配
        image_files = {f.stem for f in iter_image_files(images_dir)}
        label_files = set(f.stem for f in labels_dir.glob("*.txt"))

        # 检查是否有图像没有对应的标签
        missing_labels = image_files - label_files
        if missing_labels:
            errors.append(f"发现 {len(missing_labels)} 个图像文件没有对应的标签文件")

        # 检查是否有标签没有对应的图像
        missing_images = label_files - image_files
        if missing_images:
            errors.append(f"发现 {len(missing_images)} 个标签文件没有对应的图像文件")

        # 验证类别文件（如果提供）
        if classes_file:
            classes_path = Path(classes_file)
            if not classes_path.exists():
                errors.append(f"类别文件不存在: {classes_file}")
            else:
                try:
                    with open(classes_path, "r", encoding="utf-8") as f:
                        classes = [line.strip() for line in f if line.strip()]
                    if not classes:
                        errors.append("类别文件为空")
                except Exception as e:
                    errors.append(f"读取类别文件失败: {e}")

        return len(errors) == 0, errors

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取输入验证统计信息（增强版：新增功能）

        Returns:
            统计字典
        """
        stats = {
            "total_validations": self._total_validations,
            "successful_validations": self._successful_validations,
            "failed_validations": self._failed_validations,
            "success_rate": (
                self._successful_validations / self._total_validations if self._total_validations > 0 else 0.0
            ),
            "validation_by_type": self._validation_by_type.copy(),
        }
        return stats

    def __enter__(self):
        """上下文管理器入口（增强版：新增功能）"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口（增强版：新增功能）"""
        if self.logger:
            self.logger.info("输入验证器退出。")
        return False

    def reset_statistics(self):
        """重置统计信息（增强版：新增功能）"""
        self._total_validations = 0
        self._successful_validations = 0
        self._failed_validations = 0
        self._validation_by_type.clear()
        self.logger.info("输入验证统计信息已重置。")


def create_input_validator(logger: Optional[logging.Logger] = None) -> InputValidator:
    """
    创建输入验证器实例

    Args:
        logger: 日志记录器

    Returns:
        InputValidator实例
    """
    return InputValidator(logger=logger)


if __name__ == "__main__":
    # 测试验证器
    import logging

    logging.basicConfig(level=logging.INFO)

    validator = create_input_validator()

    # 测试路径验证
    from yolov8.utils.common.standardized_logger import get_logger

    logger = get_logger(__name__)
    is_valid, error = validator.validate_path("/etc/passwd", base_dir="/home")
    logger.info(f"路径验证: {is_valid}, 错误: {error}")
    print(f"路径验证: {is_valid}, 错误: {error}")  # 保留print用于直接输出

    # 测试文件名清理
    sanitized = validator.sanitize_filename("../../etc/passwd")
    logger.info(f"文件名清理: {sanitized}")
    print(f"文件名清理: {sanitized}")  # 保留print用于直接输出
