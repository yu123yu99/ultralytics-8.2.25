#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8.core.data — 数据加载器兼容适配层
由数据管道智能体维护（2026-02-21）

将 yolov8.data.loaders 下的实现重新暴露，以满足测试和外部模块的导入契约。
实际实现位于：
  - yolov8.data.loaders.loaders (ImageLoader / VideoLoader / CameraLoader)
  - yolov8.data.validators.dataset_validator (DatasetValidator)

此文件禁止包含任何业务逻辑，只做 re-export。
"""

from yolov8.data.loaders.loaders import (
    ImageLoader as ImageDataLoader,
    VideoLoader as VideoFileDataLoader,
    CameraLoader as CameraDataLoader,
)
from yolov8.data.validators.dataset_validator import DatasetValidator


def create_data_loader(source: str, cfg=None):
    """
    数据加载器工厂函数：根据 source 类型自动路由。

    路由规则：
        - 纯数字字符串      → CameraDataLoader（摄像头索引）
        - 以 .mp4/.avi 结尾 → VideoFileDataLoader
        - 其余              → ImageDataLoader（目录或单张图片）

    Args:
        source: 输入源（目录路径 / 视频路径 / 摄像头索引字符串）
        cfg:    ConfigManager 实例，可选

    Returns:
        对应的 DataLoader 实例
    """
    from yolov8.utils.config import get_config_manager
    if cfg is None:
        cfg = get_config_manager()

    s = str(source).strip()

    # 摄像头：纯数字
    if s.isdigit():
        return CameraDataLoader(int(s), cfg)

    # 视频文件
    video_exts = (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv")
    if any(s.lower().endswith(ext) for ext in video_exts):
        return VideoFileDataLoader(s, cfg)

    # 目录/图片
    return ImageDataLoader(s, cfg)
