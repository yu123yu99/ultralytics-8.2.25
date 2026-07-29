#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
core/data 数据加载器包
提供统一的数据源访问接口，支持图片目录、视频文件和摄像头流。
"""

from yolov8.core.data.image_data_loader import ImageDataLoader
from yolov8.core.data.video_data_loader import VideoFileDataLoader
from yolov8.core.data.camera_data_loader import CameraDataLoader
from yolov8.core.interfaces import AbstractDataLoader
from yolov8.data.validators.dataset_validator import DatasetValidator
from typing import Union
import os


def create_data_loader(
    source: Union[str, int],
    config=None,
) -> AbstractDataLoader:
    """
    工厂函数：根据 source 类型自动选择并实例化合适的 DataLoader。

    规则：
    - int / str 数字      → CameraDataLoader（摄像头）
    - 视频文件扩展名        → VideoFileDataLoader
    - 目录或其他图片路径   → ImageDataLoader

    Args:
        source: 数据源，可以是目录路径、文件路径或摄像头设备 ID。
        config: ConfigManager 实例，None 时自动从全局获取。

    Returns:
        AbstractDataLoader 实例。
    """
    if config is None:
        from yolov8.utils.config import get_config_manager
        config = get_config_manager()

    # 摄像头（设备 ID）
    if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
        return CameraDataLoader(device=int(source), config=config)

    source_str = str(source)

    # 视频文件
    VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm", ".ts"}
    ext = os.path.splitext(source_str)[1].lower()
    if ext in VIDEO_EXTENSIONS:
        return VideoFileDataLoader(video_path=source_str, config=config)

    # 图片目录或单张图片
    return ImageDataLoader(path=source_str, config=config)


__all__ = [
    "AbstractDataLoader",
    "ImageDataLoader",
    "VideoFileDataLoader",
    "CameraDataLoader",
    "DatasetValidator",
    "create_data_loader",
]
