# -*- coding: utf-8 -*-
"""
yolov8/tests/test_exporter_pipeline.py — 模型导出 Pipeline 单元测试
"""
import os
import pytest
from unittest.mock import MagicMock, patch

from yolov8.deployment.exporter_pipeline import ModelExportPipeline


def test_exporter_pipeline_onnx_and_trt_success():
    """测试在 CPU/CUDA 支持完备下，模型转换成功"""
    pipeline = ModelExportPipeline()

    test_config = {
        "gui.defaults.deploy.export_onnx_enabled": True,
        "gui.defaults.deploy.trt_fp16_enabled": True
    }

    # 针对性打桩 os.path.exists，仅对 dummy.pt 返回 True，其他真实路径原样保留，防止影响 OpenCV 载入
    original_exists = os.path.exists
    def mock_exists(path):
        if "dummy.pt" in str(path):
            return True
        return original_exists(path)

    # 1. 测试在 CPU/CUDA 支持完备下，模型转换成功
    with patch("os.path.exists", side_effect=mock_exists), \
         patch("ultralytics.YOLO") as mock_yolo, \
         patch("torch.cuda.is_available", return_value=True), \
         patch.object(pipeline, "_cfg_get", side_effect=lambda key, default: test_config.get(key, default)):
        
        mock_model = MagicMock()
        mock_model.export.side_effect = lambda format, **kw: f"dummy.{format}"
        mock_yolo.return_value = mock_model

        res = pipeline.run_export_pipeline("dummy.pt")
        
        assert res["status"] == "success"
        assert res["onnx_path"] == "dummy.onnx"
        assert res["engine_path"] == "dummy.engine"
        assert any("ONNX export success" in log for log in res["logs"])
        assert any("TensorRT export success" in log for log in res["logs"])


def test_exporter_pipeline_no_cuda_fallback():
    """测试没有 GPU/CUDA 时，TensorRT 导出自动安全降级，系统保持部分成功"""
    pipeline = ModelExportPipeline()

    test_config = {
        "gui.defaults.deploy.export_onnx_enabled": True,
        "gui.defaults.deploy.trt_fp16_enabled": True
    }

    # 针对性打桩 os.path.exists
    original_exists = os.path.exists
    def mock_exists(path):
        if "dummy.pt" in str(path):
            return True
        return original_exists(path)

    # 2. 模拟没有 CUDA
    with patch("os.path.exists", side_effect=mock_exists), \
         patch("ultralytics.YOLO") as mock_yolo, \
         patch("torch.cuda.is_available", return_value=False), \
         patch.object(pipeline, "_cfg_get", side_effect=lambda key, default: test_config.get(key, default)):
        
        mock_model = MagicMock()
        mock_model.export.side_effect = lambda format, **kw: f"dummy.{format}"
        mock_yolo.return_value = mock_model

        res = pipeline.run_export_pipeline("dummy.pt")
        
        assert res["status"] == "partial_success"
        assert res["onnx_path"] == "dummy.onnx"
        assert res["engine_path"] is None
        assert any("TensorRT export warning" in log for log in res["logs"])
