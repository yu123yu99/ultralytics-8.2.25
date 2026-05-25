#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
【模型精度对齐验证工具 - Precision Aligner】
工业级验收利器：比对原始 .pt (FP32) 与导出后的 .engine (FP16/INT8) 之间的数值差异。
计算 Box-level 的坐标偏移均值 (mAE) 以及置信度漂移。
"""

import time
import numpy as np
import logging
from typing import Dict, List

logger = logging.getLogger(__name__)

class PrecisionAligner:
    
    def __init__(self, pt_model, engine_model):
        self.pt = pt_model
        self.eg = engine_model
        
    def _calculate_iou(self, boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        return interArea / float(boxAArea + boxBArea - interArea + 1e-6)

    def compare_on_image(self, img_path: str, conf=0.25):
        """在单张图上执行对齐测试"""
        t1 = time.time()
        res_pt = self.pt(img_path, conf=conf, verbose=False)
        dt_pt = (time.time() - t1) * 1000
        
        t2 = time.time()
        res_eg = self.eg(img_path, conf=conf, verbose=False)
        dt_eg = (time.time() - t2) * 1000
        
        # 提取 PT 预测
        preds_pt = []
        for b in res_pt[0].boxes:
            preds_pt.append({'box': b.xyxy[0].cpu().numpy().tolist(), 'cls': int(b.cls.item()), 'conf': float(b.conf.item())})
            
        # 提取 Engine 预测
        preds_eg = []
        for b in res_eg[0].boxes:
            preds_eg.append({'box': b.xyxy[0].cpu().numpy().tolist(), 'cls': int(b.cls.item()), 'conf': float(b.conf.item())})
            
        # 对齐分析：以 PT 为基准寻找匹配的 Engine Box
        diffs = []
        matched_eg = set()
        
        for p in preds_pt:
            best_iou = 0
            best_idx = -1
            for idx, e in enumerate(preds_eg):
                if idx in matched_eg: continue
                if e['cls'] != p['cls']: continue
                
                iou = self._calculate_iou(p['box'], e['box'])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            
            if best_iou > 0.5:
                matched_eg.add(best_idx)
                e_match = preds_eg[best_idx]
                
                # 计算差异
                box_diff = np.abs(np.array(p['box']) - np.array(e_match['box'])).mean()
                conf_diff = abs(p['conf'] - e_match['conf'])
                diffs.append({'iou': best_iou, 'box_mae': box_diff, 'conf_mae': conf_diff})
                
        metrics = {
            "pt_latency_ms": dt_pt,
            "engine_latency_ms": dt_eg,
            "speedup_ratio": dt_pt / (dt_eg + 1e-6),
            "matched_count": len(diffs),
            "pt_total": len(preds_pt),
            "engine_total": len(preds_eg),
            "mean_iou": np.mean([d['iou'] for d in diffs]) if diffs else 0,
            "mean_box_mae_px": np.mean([d['box_mae'] for d in diffs]) if diffs else 0,
            "mean_conf_mae": np.mean([d['conf_mae'] for d in diffs]) if diffs else 0
        }
        
        # 定性评估
        if metrics['mean_iou'] > 0.98 and metrics['mean_box_mae_px'] < 1.0:
            metrics['alignment_status'] = "完美对齐 (Pixel Perfect)"
        elif metrics['mean_iou'] > 0.9:
            metrics['alignment_status'] = "高精度 (High Fidelity)"
        else:
            metrics['alignment_status'] = "存在可见漂移 (Significant Drift)"
            
        return metrics
