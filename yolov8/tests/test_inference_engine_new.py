from pathlib import Path
import pytest
from unittest.mock import MagicMock, patch
import os
import sys

sys.path.insert(0, os.path.abspath((Path(os.path.dirname(__file__)) / "..")))

from yolov8.core.inference.inference_engine import InferenceEngine

def test_inference_engine_init():
    """测试 InferenceEngine 初始化"""
    engine = InferenceEngine(MagicMock())
    assert engine.model is None

@patch("yolov8.core.inference.inference_engine.load_yolo_module_with_retry")
def test_inference_predict_flow(mock_load):
    """测试推理流程与 Tensor 转换"""
    mock_yolo_instance = MagicMock()
    mock_yolo_cls = MagicMock(return_value=mock_yolo_instance)
    mock_load.return_value = (MagicMock(), mock_yolo_cls)
    
    # 模拟 Ultralytics 的 Results 对象
    mock_res = MagicMock()
    mock_res.orig_shape = (480, 640)
    mock_res.names = {0: "person"}
    
    mock_box = MagicMock()
    mock_box.xyxy = [[10, 20, 100, 200]]
    mock_box.conf = [0.9]
    mock_box.cls = [0]
    mock_res.boxes = [mock_box]
    
    mock_yolo_instance.predict.return_value = [mock_res]
    
    engine = InferenceEngine(MagicMock())
    engine.load_model("dummy.pt")
    
    result = engine.predict("test.jpg")
    
    assert result.width == 640
    assert result.height == 480
    assert len(result.detections) == 1
    assert result.detections[0].class_name == "person"
    assert result.detections[0].x1 == 10.0
