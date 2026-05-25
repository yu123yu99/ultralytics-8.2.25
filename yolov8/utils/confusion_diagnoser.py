#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型混淆诊断引擎 (Model Confusion Diagnoser)
处理跨精度实时对比与混淆矩阵累计。
"""

import numpy as np
import torch
from ultralytics import YOLO


class ConfusionDiagnoser:
    """跨精度对比与特征诊断核心"""

    def __init__(self, model_fp32_path: str, model_int8_path: str = None):
        self.model_fp32 = YOLO(model_fp32_path)
        self.model_int8 = YOLO(model_int8_path) if model_int8_path else None
        self.confusion_data = {}  # 实时累计混淆指标
        print(f"[ConfusionDiagnoser] Mounted. Base: FP32, Compare: {'INT8' if model_int8_path else 'None'}")

    def compare_inference(self, frame):
        """对比双路径推理结果"""
        res_fp32 = self.model_fp32(frame, verbose=False)[0]

        comparison = {"fp32_count": len(res_fp32.boxes) if res_fp32.boxes else 0, "status": "normal", "diff_score": 0.0}

        if self.model_int8:
            res_int8 = self.model_int8(frame, verbose=False)[0]
            int8_count = len(res_int8.boxes) if res_int8.boxes else 0
            comparison["int8_count"] = int8_count

            # ✅ 新增：跨精度特征偏移分析 (Feature Shift Analysis)
            # 通过分析推理时的预测头输出差异
            if comparison["fp32_count"] > 0 and int8_count > 0:
                diff_map = (
                    np.abs(res_fp32.probs.data.cpu().numpy() - res_int8.probs.data.cpu().numpy())
                    if hasattr(res_fp32, "probs")
                    else np.zeros(1)
                )
                comparison["feature_shift"] = np.mean(diff_map)

            # 计算差异得分
            conf_fp32 = np.mean(res_fp32.boxes.conf.cpu().numpy()) if comparison["fp32_count"] > 0 else 0
            conf_int8 = np.mean(res_int8.boxes.conf.cpu().numpy()) if int8_count > 0 else 0
            comparison["diff_score"] = abs(conf_fp32 - conf_int8)

            if comparison["fp32_count"] != int8_count:
                comparison["status"] = "mismatch"  # 检出数量不匹配 (量化导致 FN/FP)

        return comparison, res_fp32

    def update_confusion_matrix(self, pred, target):
        """更新实时混淆矩阵 (演示逻辑)"""
        # tp/fp/fn 累计略...
        pass
