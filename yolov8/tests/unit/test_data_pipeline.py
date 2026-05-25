#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据流与预处理单元测试
覆盖图像加载、视频加载、预处理算子和数据集校验核心逻辑。
"""

import pytest
import numpy as np
import cv2
import os
from pathlib import Path
from typing import Tuple
from yolov8.core.data import ImageDataLoader, VideoFileDataLoader, create_data_loader
from yolov8.utils.data.yolo_preprocessor import YOLOPreprocessor
from yolov8.utils.data.dataset_validator import DatasetValidator
from yolov8.utils.config import get_config_manager


@pytest.fixture
def mock_dataset(tmp_path):
    """创建一个符合 YOLO 格式的临时测试数据集"""
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir()
    lbl_dir.mkdir()

    # 1. 创建一张正常图
    img1_path = img_dir / "test1.jpg"
    img1 = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.imwrite(str(img1_path), img1)
    
    with open(lbl_dir / "test1.txt", "w") as f:
        f.write("0 0.5 0.5 0.2 0.2\n")

    # 2. 创建一张越界标签图
    img2_path = img_dir / "test2.jpg"
    cv2.imwrite(str(img2_path), img1)
    with open(lbl_dir / "test2.txt", "w") as f:
        f.write("0 1.5 0.5 0.2 0.2\n")  # 1.5 越界

    # 3. 创建一张孤立图片 (无标签)
    img3_path = img_dir / "orphan.jpg"
    cv2.imwrite(str(img3_path), img1)

    return tmp_path


def test_image_loader_directory(mock_dataset):
    """验证图片目录加载器"""
    config = get_config_manager()
    loader = ImageDataLoader(mock_dataset / "images", config=config)

    frames = list(loader)
    assert len(frames) == 3  # test1, test2, orphan
    # frame_ids 应从 0 开始
    assert frames[0]["frame_id"] == 0
    # 所有帧来源应包含这三个文件（不依赖字母序）
    sources = {Path(f["source"]).name for f in frames}
    assert "test1.jpg" in sources
    assert "orphan.jpg" in sources
    assert frames[0]["raw"].shape == (100, 100, 3)


def test_yolo_preprocessor_letterbox():
    """验证 Letterbox 缩放"""
    config = get_config_manager()
    prep = YOLOPreprocessor(config)
    
    # 输入 100x200
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    imgsz = config.get("training.imgsz", 640)
    
    processed, ratio, (dw, dh) = prep.letterbox(img)
    
    assert processed.shape == (imgsz, imgsz, 3)
    # 比例应保持一致 (imgsz / 200 = ratio[0])
    assert ratio[0] == imgsz / 200


def test_dataset_validator(mock_dataset):
    """验证数据集校验器"""
    config = get_config_manager()
    v = DatasetValidator(config)
    report = v.validate_dataset(str(mock_dataset))
    
    assert report.is_valid is False
    assert report.summary["total_images"] == 3
    assert report.summary["orphan_images"] == 1
    assert report.summary["out_of_bound_labels"] == 1
    
    # 查找特定详细错误
    error_types = [e.error_type for e in report.errors]
    assert "ORPHAN" in error_types
    assert "OUT_OF_BOUNDS" in error_types


def test_factory_creation(mock_dataset):
    """验证工厂函数能否正确路由"""
    # 路由到图片加载器
    loader = create_data_loader(str(mock_dataset / "images"))
    assert isinstance(loader, ImageDataLoader)
    
    # 路由到摄像头 (Mock 数字字符串)
    loader_cam = create_data_loader("0")
    from yolov8.core.data import CameraDataLoader
    assert isinstance(loader_cam, CameraDataLoader)
    loader_cam.release()
