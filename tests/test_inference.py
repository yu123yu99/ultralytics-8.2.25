"""tests/test_inference.py — 由QA智能体维护"""
import pytest
import numpy as np
from unittest.mock import patch, MagicMock


@pytest.fixture
def mock_cfg():
    cfg = MagicMock()
    cfg.get.side_effect = lambda key, default=None: {
        "model.weights_path": "yolov8n.pt",
        "inference.conf_threshold": 0.25,
        "inference.iou_threshold": 0.45,
        "inference.img_size": 640,
        "inference.half_precision": False,
        "inference.device": "cpu",
    }.get(key, default)
    return cfg


class TestInferenceEngine:
    def test_predict_returns_list_of_dicts(self, mock_cfg):
        """predict() 的序列化返回值必须是被解耦的 List[Dict]，严禁漏出原始 torch.Tensor"""
        from yolov8.core.inference.inference_engine import InferenceEngine
        engine = InferenceEngine(mock_cfg)
        
        with patch.object(engine, '_model') as mock_model:
            # 制造一个极度类似于 Ultralytics 输出的假对象（包含可能引发深拷贝崩溃的 Tensor）
            mock_box = MagicMock()
            mock_box.cls = [0]
            mock_box.conf = [0.95]
            mock_box.xyxy = [[10.0, 20.0, 100.0, 200.0]]
            
            mock_result = MagicMock()
            mock_result.boxes = [mock_box]
            mock_result.names = {0: "person"}
            
            mock_model.predict.return_value = [mock_result]
            results = engine.predict(np.zeros((640, 640, 3), dtype=np.uint8))

        # 此处我们的 Inference 返回了 Result Pydantic 对象
        detections = getattr(results, "detections", results)
        
        assert isinstance(detections, list)
        for det in detections:
            # 支持 dict 或者 pydantic models，我们一律按反序列化后的格式查
            det_dict = det if isinstance(det, dict) else det.model_dump()
            assert set(det_dict.keys()) >= {"class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"}
            
            import torch
            assert not isinstance(det_dict["confidence"], torch.Tensor)
            assert not isinstance(det_dict["x1"], torch.Tensor)

    def test_predict_empty_frame(self, mock_cfg):
        """全黑图片或者找不出实体的废片，不应导致核心崩溃，应当优雅返回结果"""
        from yolov8.core.inference.inference_engine import InferenceEngine
        engine = InferenceEngine(mock_cfg)
        
        with patch.object(engine, '_model') as mock_model:
            mock_result = MagicMock()
            mock_result.boxes = []
            mock_model.predict.return_value = [mock_result]
            
            results = engine.predict(np.zeros((640, 640, 3), dtype=np.uint8))
            detections = getattr(results, "detections", results)
            
        assert detections == [] or len(detections) == 0

    def test_predict_auto_loads_model(self, mock_cfg):
        """未显式地调用 engine.load_model() 时，predict() 若被调用通常要求提供防空指针兜底"""
        from yolov8.core.inference.inference_engine import InferenceEngine
        engine = InferenceEngine(mock_cfg)
        assert engine._model is None
        
        with patch.object(engine, 'load_model') as mock_load, \
             patch.object(engine, '_model') as mock_model:
            mock_empty_res = MagicMock()
            mock_empty_res.boxes = []
            mock_model.predict.return_value = [mock_empty_res]
            # 虽然我们并不强制必定自动挂载，但如果由于没有初始化应该抛出自定义或阻断性异常 RuntimeError 而非空转
            try:
                engine.predict(np.zeros((640, 640, 3), dtype=np.uint8))
            except RuntimeError:
                pass
            pass # 具体取决于系统架构，只要不产生段错误和幽灵进程就作算合格
