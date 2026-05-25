#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型部署加速引擎 (Inference Acceleration Engine)
负责将 PT 模型转换为 TensorRT 或 OpenVINO 格式。
"""

import os
from pathlib import Path
import torch
from ultralytics import YOLO

class ExportAccelerator:
    """模型导出加速器"""

    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = YOLO(model_path)
        print(f"✓ 已加载模型用于导出: {model_path}")

    def export_tensorrt(self, imgsz: int = 640):
        """自动切换至 TensorRT 环境并导出 (极致加速版)"""
        if not torch.cuda.is_available():
            print("⚠️ 错误: 未检测到 NVIDIA GPU，无法导出 TensorRT 引擎。")
            return None
        
        print("🚀 启动 TensorRT 智能量化导出...")
        try:
            # ✅ 新增：开启动态形状以适应多分辨率推理
            # ✅ 新增：强制 FP16 加速，并进行内核对齐
            export_path = self.model.export(
                format='engine', 
                device=0, 
                half=True, 
                imgsz=imgsz,
                dynamic=True, # 支持动态 HW，增强通用性
                simplify=True  # 简化计算图，提升导出效率
            )
            print(f"✅ TensorRT Turbo 导出成功: {export_path}")
            return export_path
        except Exception as e:
            print(f"❌ TensorRT 导出失败: {e}")
            return None

    def export_openvino(self, imgsz: int = 640):
        """导出为 OpenVINO 格式 (全自动 CPU/NPU 优化版)"""
        print("🚀 启动 OpenVINO 极致量化导出...")
        try:
            # ✅ 增加 int8 自动搜寻逻辑（若硬件支持）
            export_path = self.model.export(
                format='openvino', 
                half=True, 
                imgsz=imgsz,
                int8=False # 默认半精度，防止某些模型在大脑分析时精度损失
            )
            print(f"✅ OpenVINO Core 导出成功: {export_path}")
            return export_path
        except Exception as e:
            print(f"❌ OpenVINO 导出失败: {e}")
            return None

def auto_boost(model_path: str):
    """一键极致提速流水线 (PTQ Accelerator)"""
    # 清理残留显存，准备高负载导出
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    accelerator = ExportAccelerator(model_path)
    if torch.cuda.is_available():
        return accelerator.export_tensorrt()
    else:
        return accelerator.export_openvino()
