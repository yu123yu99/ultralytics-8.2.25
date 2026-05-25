#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GUI测试配置和Fixtures
"""
import pytest
import sys
import os
from pathlib import Path
from unittest.mock import Mock

# 添加项目路径
project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


@pytest.fixture(scope="session")
def qapp():
    """创建QApplication实例(会话级别,整个测试会话共享)"""
    try:
        from PySide6.QtWidgets import QApplication
        
        app = QApplication.instance()
        if app is None:
            app = QApplication(sys.argv)
        yield app
        # 不清理,保持单例
    except ImportError:
        pytest.skip("PySide6不可用")


@pytest.fixture
def mock_config():
    """模拟配置对象"""
    try:
        from yolov8.utils.config import Config
        return Config()
    except Exception:
        # 如果Config不可用,返回Mock对象
        config = Mock()
        config.get = Mock(return_value=None)
        config.set = Mock()
        config.save = Mock()
        return config


@pytest.fixture
def temp_model_path(tmp_path):
    """创建临时模型文件"""
    model_file = tmp_path / "test_model.pt"
    model_file.touch()
    return str(model_file)


@pytest.fixture
def temp_dataset_path(tmp_path):
    """创建临时数据集目录"""
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    
    # 创建基本结构
    (dataset_dir / "images").mkdir()
    (dataset_dir / "labels").mkdir()
    (dataset_dir / "images" / "train").mkdir()
    (dataset_dir / "images" / "val").mkdir()
    (dataset_dir / "labels" / "train").mkdir()
    (dataset_dir / "labels" / "val").mkdir()
    
    return str(dataset_dir)


@pytest.fixture
def temp_config_file(tmp_path):
    """创建临时配置文件"""
    config_file = tmp_path / "config.yaml"
    config_content = """
model:
  type: yolov8n.pt
  device: cpu
  imgsz: 640

training:
  epochs: 10
  batch_size: 16
  learning_rate: 0.01
"""
    config_file.write_text(config_content)
    return str(config_file)


@pytest.fixture
def mock_training_thread():
    """模拟训练线程"""
    thread = Mock()
    thread.start = Mock()
    thread.stop = Mock()
    thread.isRunning = Mock(return_value=False)
    return thread


@pytest.fixture
def skip_if_no_display():
    """如果没有显示环境则跳过测试"""
    if sys.platform == "linux" and not os.environ.get('DISPLAY'):
        pytest.skip("需要显示环境")
    if sys.platform == "win32":
        # Windows通常有显示环境
        pass
