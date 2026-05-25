#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集校验器包 (Dataset Validators Package)
由数据管道智能体维护 — 2026-02-21

提供 YOLO 格式数据集的完整性、格式合法性校验。
校验器只读取文件，不修改任何原始数据。
"""

from yolov8.data.validators.dataset_validator import DatasetValidator

__all__ = [
    "DatasetValidator",
]
