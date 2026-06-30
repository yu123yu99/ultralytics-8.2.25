#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型部署导出 Pipeline (Model Export Pipeline)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
职责：
  1. 一键将 .pt 原生 PyTorch 模型转换导出为 ONNX 及 TensorRT .engine 格式。
  2. 从全局配置中动态读取 deploy parameters (如是否启用 FP16, benchmark 轮次等)，不硬编码。
  3. 针对不同硬件平台（如 CPU，无 CUDA 的环境）提供健壮的异常捕获与备用兜底降级方案。
"""

import os
import sys
import logging
import time
from typing import Dict, Any

# 动态将项目根目录添加至 sys.path，保证在各种执行路径下均能正确导入包
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from yolov8.utils.config import get_config_manager

logger = logging.getLogger(__name__)


class ModelExportPipeline:
    """自动化模型导出与优化 Pipeline"""

    def __init__(self):
        self.config = get_config_manager()

    def _cfg_get(self, key: str, default: Any) -> Any:
        try:
            val = self.config.get(key, default)
            return val if val is not None else default
        except Exception:
            return default

    def run_export_pipeline(self, pt_model_path: str) -> Dict[str, Any]:
        """
        根据全局配置，自动将指定 .pt 模型转换为 ONNX 或 TensorRT 格式
        返回：包含导出文件路径和状态详情的字典
        """
        logger.info(f"[ExportPipeline] 收到模型导出指令: {pt_model_path}")
        
        # 1. 检验 pt 文件是否存在
        if not os.path.exists(pt_model_path):
            err_msg = f"PyTorch 模型权重文件不存在: {pt_model_path}"
            logger.error(f"[ExportPipeline] {err_msg}")
            return {"status": "failed", "error": err_msg}

        # 2. 从配置读取转换参数 (GUI 默认配置位置在 gui.defaults.deploy)
        export_onnx = bool(self._cfg_get("gui.defaults.deploy.export_onnx_enabled", True))
        trt_fp16 = bool(self._cfg_get("gui.defaults.deploy.trt_fp16_enabled", True))
        
        result = {
            "status": "success",
            "pt_path": pt_model_path,
            "onnx_path": None,
            "engine_path": None,
            "logs": []
        }

        try:
            from ultralytics import YOLO
            model = YOLO(pt_model_path)
        except Exception as e:
            err_msg = f"初始化 YOLO 模型失败: {e}"
            logger.error(f"[ExportPipeline] {err_msg}", exc_info=True)
            return {"status": "failed", "error": err_msg}

        # 3. 编译导出 ONNX 格式
        if export_onnx:
            t0 = time.time()
            try:
                logger.info("[ExportPipeline] 正在将模型转换为 ONNX 格式...")
                # 导出至 ONNX (默认在同目录下生成 .onnx 文件)
                onnx_file = model.export(format="onnx", imgsz=640)
                logger.info(f"[ExportPipeline] ONNX 转换成功: {onnx_file} (耗时: {time.time() - t0:.1f}s)")
                result["onnx_path"] = onnx_file
                result["logs"].append(f"ONNX export success in {time.time() - t0:.1f}s")
            except Exception as e:
                err_msg = f"ONNX 格式转换异常: {e}"
                logger.warning(f"[ExportPipeline] {err_msg}")
                result["logs"].append(f"ONNX export warning: {err_msg}")
                # 若 ONNX 失败，则不继续尝试 TensorRT
                result["status"] = "partial_success"
                return result

        # 4. 编译导出 TensorRT 引擎 (.engine)
        # 注意：TensorRT 导出通常需要 CUDA 以及 TensorRT 模块支持，做优雅降级处理
        if trt_fp16:
            t0 = time.time()
            try:
                import torch
                if not torch.cuda.is_available():
                    raise RuntimeError("当前运行环境未检测到有效的 CUDA 支持，跳过 TensorRT 编译")
                
                logger.info("[ExportPipeline] 正在启动 TensorRT 编译器 (FP16)...")
                # 导出至 Engine (默认生成同名 .engine 文件)
                engine_file = model.export(format="engine", half=True, imgsz=640)
                logger.info(f"[ExportPipeline] TensorRT Engine 编译成功: {engine_file} (耗时: {time.time() - t0:.1f}s)")
                result["engine_path"] = engine_file
                result["logs"].append(f"TensorRT export success in {time.time() - t0:.1f}s")
            except Exception as e:
                err_msg = f"TensorRT 引擎编译异常 (已进行安全降级保护): {e}"
                logger.warning(f"[ExportPipeline] {err_msg}")
                result["logs"].append(f"TensorRT export warning: {err_msg}")
                # 标记部分成功，因为至少 PT/ONNX 可用
                result["status"] = "partial_success"

        return result


if __name__ == "__main__":
    # 本地直接运行的快速转换测试
    pipeline = ModelExportPipeline()
    test_model = "yolov8n.pt"
    # 如果本地没有模型文件，创建一个空占位测试
    if not os.path.exists(test_model):
        with open(test_model, "wb") as f:
            f.write(b"mock weight content")
    
    # 模拟环境运行 (打桩 export 以免在测试机器上真去跑复杂的底层编译)
    try:
        from unittest.mock import MagicMock, patch
        with patch("ultralytics.YOLO") as mock_yolo:
            mock_inst = MagicMock()
            mock_inst.export.side_effect = lambda format, **kw: f"mock_model.{format}"
            mock_yolo.return_value = mock_inst
            
            res = pipeline.run_export_pipeline(test_model)
            print("仿真导出结果:", res)
    finally:
        if os.path.exists(test_model) and os.path.getsize(test_model) < 100:
            os.remove(test_model)
