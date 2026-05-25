from pathlib import Path
import pytest
from unittest.mock import MagicMock, patch
import os
import sys

# 注入项目路径
sys.path.insert(0, os.path.abspath((Path(os.path.dirname(__file__)) / "..")))

from yolov8.core.training.yolo_trainer import YOLOTrainer

def test_yolo_trainer_init():
    """测试 YOLOTrainer 初始化"""
    mock_config = MagicMock()
    trainer = YOLOTrainer(mock_config)
    assert trainer.config == mock_config
    assert trainer.model is None

@patch("yolov8.core.training.yolo_trainer.load_yolo_module_with_retry")
def test_yolo_trainer_setup(mock_load):
    """测试 setup 逻辑"""
    mock_yolo_cls = MagicMock()
    mock_load.return_value = (MagicMock(), mock_yolo_cls)
    
    mock_config = MagicMock()
    mock_config.get.return_value = "yolov8n.pt"
    
    trainer = YOLOTrainer(mock_config)
    # mock path_helper
    trainer.path_helper = MagicMock()
    trainer.path_helper.get_model_path.return_value = "dummy.pt"
    
    trainer.setup()
    assert trainer.model is not None
    mock_yolo_cls.assert_called_once()
