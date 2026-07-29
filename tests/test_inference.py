"""tests/test_inference.py — 由QA智能体维护"""
import os
from pathlib import Path
from types import SimpleNamespace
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
    def test_cpu_predict_restores_cuda_runtime_state(self, mock_cfg, monkeypatch):
        import torch

        from yolov8.core.inference.inference_engine import InferenceEngine

        engine = InferenceEngine(mock_cfg)
        mock_model = MagicMock()

        def mutate_cuda_state(*_args, **_kwargs):
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            torch.cuda._cached_device_count = 0
            return []

        mock_model.predict.side_effect = mutate_cuda_state
        engine._model = mock_model
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        monkeypatch.setattr(torch.cuda, "_cached_device_count", 1)

        engine.predict(np.zeros((8, 8, 3), dtype=np.uint8))

        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
        assert torch.cuda._cached_device_count == 1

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

    def test_predict_normalizes_path_source_and_stream_generator(self, mock_cfg):
        from yolov8.core.inference.inference_engine import InferenceEngine

        engine = InferenceEngine(mock_cfg)
        model = MagicMock()
        iteration_lock_states = []

        def stream_results():
            iteration_lock_states.append(engine._lock._is_owned())
            yield SimpleNamespace(boxes=[], names={}, orig_shape=(480, 640))

        model.predict.return_value = stream_results()
        engine._model = model
        source = Path("frame.jpg")

        result = engine.predict(source, stream=True)

        assert result.image_path == str(source)
        assert (result.width, result.height) == (640, 480)
        assert result.detections == []
        assert iteration_lock_states == [True]

    def test_predict_empty_stream_preserves_numpy_dimensions(self, mock_cfg):
        from yolov8.core.inference.inference_engine import InferenceEngine

        engine = InferenceEngine(mock_cfg)
        model = MagicMock()
        model.predict.return_value = iter(())
        engine._model = model
        source = np.zeros((12, 34, 3), dtype=np.uint8)

        result = engine.predict(source, stream=True)

        assert result.image_path == "numpy_array"
        assert (result.width, result.height) == (34, 12)
        assert result.detections == []

    def test_auto_device_resolution_is_case_insensitive(self, mock_cfg, monkeypatch):
        from yolov8.core.inference.inference_engine import InferenceEngine
        from yolov8.utils import device_resolution

        engine = InferenceEngine(mock_cfg)
        monkeypatch.setattr(device_resolution, "torch_cuda_is_usable", lambda _torch: False)
        assert engine._resolve_device(" AUTO ") == "cpu"

        monkeypatch.setattr(device_resolution, "torch_cuda_is_usable", lambda _torch: True)
        assert engine._resolve_device("Auto") == 0

    def test_predict_auto_loads_model(self, mock_cfg):
        """未显式加载模型时，predict() 必须先完成自动加载。"""
        from yolov8.core.inference.inference_engine import InferenceEngine

        engine = InferenceEngine(mock_cfg)
        assert engine._model is None
        model = MagicMock()
        model.predict.return_value = [
            SimpleNamespace(boxes=[], names={}, orig_shape=(8, 8))
        ]

        def load_model(_path=None):
            engine._model = model

        with patch.object(engine, "load_model", side_effect=load_model) as mocked_load:
            result = engine.predict(np.zeros((8, 8, 3), dtype=np.uint8))

        mocked_load.assert_called_once_with()
        assert (result.width, result.height) == (8, 8)

    def test_predict_propagates_auto_load_failure(self, mock_cfg):
        from yolov8.core.inference.inference_engine import InferenceEngine

        engine = InferenceEngine(mock_cfg)
        with patch.object(
            engine,
            "load_model",
            side_effect=RuntimeError("model unavailable"),
        ):
            with pytest.raises(RuntimeError, match="model unavailable"):
                engine.predict(np.zeros((8, 8, 3), dtype=np.uint8))
