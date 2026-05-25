#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自动化导出器 (Auto Exporter)
根据硬件环境自动将 PyTorch 模型转换为 TensorRT, OpenVINO 或 ONNX 等优化格式。
"""

import os
import torch
from pathlib import Path
from typing import Optional, Any
from ultralytics import YOLO
from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.inference_config import build_inference_params

logger = get_logger(__name__)

class AutoExporter:
    """自动化模型工程引擎"""
    
    @staticmethod
    def get_optimized_model_path(original_path: str, target_format: str = "engine") -> Optional[str]:
        """
        检查是否存在已导出的优化模型
        """
        path = Path(original_path)
        ext_map = {
            "engine": ".engine",
            "openvino": "_openvino_model",
            "onnx": ".onnx",
            "tflite": ".tflite"
        }
        
        ext = ext_map.get(target_format, ".engine")
        optimized_path = path.with_suffix(ext) if target_format != "openvino" else path.parent / f"{path.stem}{ext}"
        
        if optimized_path.exists():
            return str(optimized_path)
        return None

    @staticmethod
    def export_if_needed(model_path: str, config: Any) -> str:
        """
        根据配置和环境决定是否执行导出
        """
        if not config.get("model.auto_export", False):
            return model_path

        target_format = config.get("model.export_format", "engine")
        # 自动环境探测
        if target_format == "engine" and not torch.cuda.is_available():
            logger.warning("TensorRT requested but CUDA not available. Falling back to OpenVINO/ONNX.")
            target_format = "openvino" if os.name != 'posix' else "onnx"

        optimized_path = AutoExporter.get_optimized_model_path(model_path, target_format)
        if optimized_path:
            logger.info(f"Using existing optimized model: {optimized_path}")
            return optimized_path

        # 执行导出
        try:
            logger.info(f"🚀 Starting automated export to {target_format}...")
            model = YOLO(model_path)
            
            export_args = {
                "format": target_format,
                "half": config.get("model.export_half", True),
                "int8": config.get("model.export_int8", False),
                "imgsz": int(build_inference_params(config)["imgsz"]),
            }
            
            # 执行导出并返回新路径
            new_path = model.export(**export_args)
            logger.info(f"✓ Model successfully exported to: {new_path}")
            return new_path
        except Exception as e:
            logger.error(f"Export failed: {e}. Falling back to original model.")
            return model_path
