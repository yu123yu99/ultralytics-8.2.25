#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据加载器包 (Data Loaders Package)
由数据管道智能体维护 — 2026-02-21

提供三种数据源加载器：图片、视频、摄像头流。
所有加载器均继承 AbstractDataLoader，通过迭代器协议产出标准帧字典。
"""

from yolov8.data.loaders.loaders import ImageLoader, VideoLoader, CameraLoader
from yolov8.data.loaders.preprocessor import Preprocessor

__all__ = [
    "ImageLoader",
    "VideoLoader",
    "CameraLoader",
    "Preprocessor",
]
