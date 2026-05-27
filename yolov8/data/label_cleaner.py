#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
【弱监督智能找茬与清洗引擎 - Backend】
使用教师模型对现存含有 Ground Truth 的验证集进行遍历推理，利用 IoU 和分类判定，
筛选出疑似人类标注的“漏标”、“错位/截断”、“类别手误”。
"""

import os
import cv2
import logging
import numpy as np
from pathlib import Path
from typing import List, Dict

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

logger = logging.getLogger(__name__)

class LabelCleaner:
    
    def __init__(self, teacher_model_path: str, device: str = "auto"):
        from yolov8.utils.model_manager import model_manager
        logger.info(f"[LabelCleaner] 正在通过模型管理器唤醒查错纠错导师: {teacher_model_path}")
        self.model = model_manager.get_model(teacher_model_path, device=device)

    def _read_yolo_labels(self, txt_path: str, img_w: int, img_h: int):
        """读取人工标注的真实 GT，并转为绝对坐标 (cid, x1, y1, x2, y2)"""
        gt_boxes = []
        if not os.path.exists(txt_path):
            return gt_boxes
            
        with open(txt_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    try:
                        cid = int(parts[0])
                        cx = float(parts[1]) * img_w
                        cy = float(parts[2]) * img_h
                        w = float(parts[3]) * img_w
                        h = float(parts[4]) * img_h
                    except ValueError as exc:
                        logger.debug("Invalid YOLO label skipped in %s: %s", txt_path, exc, exc_info=True)
                        continue
                    
                    x1 = cx - w / 2
                    y1 = cy - h / 2
                    x2 = cx + w / 2
                    y2 = cy + h / 2
                    gt_boxes.append((cid, x1, y1, x2, y2))
        return gt_boxes

    def _calculate_iou(self, boxA, boxB):
        xA = max(boxA[1], boxB[1])
        yA = max(boxA[2], boxB[2])
        xB = min(boxA[3], boxB[3])
        yB = min(boxA[4], boxB[4])
        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = (boxA[3] - boxA[1]) * (boxA[4] - boxA[2])
        boxBArea = (boxB[3] - boxB[1]) * (boxB[4] - boxB[2])
        return interArea / float(boxAArea + boxBArea - interArea + 1e-6)

    def audit_dataset(self, img_dir: str, label_dir: str, conf_thres: float = 0.5, iou_shift_thres: float = 0.6):
        """
        全面查错引擎。
        1. 模型高信度找到了，但原标注没有 (漏标)
        2. 模型和原图标注的框 IoU 介于特定区间，说明人工可能标的偏离了 (位置漂移)
        3. 框重合完美，但是模型说的分类和原人工分配不一样 (类别混淆)
        """
        p_img = Path(img_dir)
        p_lbl = Path(label_dir)
        
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        images = [f for f in p_img.glob("**/*") if f.is_file() and f.suffix.lower() in valid_exts]
        
        logger.info(f"[LabelCleaner] 收到 {len(images)} 张审计请求，开始自动化交叉比对...")
        
        audit_report = {
            "missing_labels": 0,    # 漏标
            "bounding_shift": 0,    # 框漂移(手抖)
            "class_confusion": 0,   # 类别错误
            "findings_by_file": {}  # 详细记录
        }
        
        for img_file in images:
            txt_file = p_lbl / (img_file.stem + ".txt")
            
            img = cv2.imread(str(img_file))
            if img is None: continue
            
            h_img, w_img, _ = img.shape
            
            # 读取人工真实数据
            gts = self._read_yolo_labels(str(txt_file), w_img, h_img)
            
            # 导师模型前向计算
            results = self.model(img, stream=False, verbose=False, conf=conf_thres)
            if not results: continue
            
            preds = []
            for box in results[0].boxes:
                if float(box.conf.item()) < conf_thres: continue
                cx1, cy1, cx2, cy2 = box.xyxy[0].cpu().numpy()
                cid = int(box.cls.item())
                preds.append((cid, cx1, cy1, cx2, cy2))
                
            # 开始进行二分对齐审查
            file_issues = []
            matched_gts = set()
            
            for p_idx, p in enumerate(preds):
                best_iou = 0.0
                best_gt_idx = -1
                
                # 寻找最高重叠度的 GT
                for g_idx, g in enumerate(gts):
                    iou = self._calculate_iou(p, g)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = g_idx
                        
                if best_iou < 0.2:
                    # 导师模型找到了，但在原标签体系里，这片区域根本碰不着人工画的框
                    file_issues.append({"type": "missing", "desc": f"可能漏标类别 {p[0]}", "box": [p[1], p[2], p[3], p[4]]})
                    audit_report["missing_labels"] += 1
                else:
                    matched_gts.add(best_gt_idx)
                    g_match = gts[best_gt_idx]
                    
                    if p[0] != g_match[0] and best_iou > 0.5:
                        # 框对上了，但是老师指责学生看错了类型
                        file_issues.append({"type": "class_conf", "desc": f"类别混淆: 人工={g_match[0]}, 模型={p[0]}", "box": [p[1], p[2], p[3], p[4]]})
                        audit_report["class_confusion"] += 1
                        
                    elif best_iou < iou_shift_thres:
                        # 分类对上了，但 IoU 偏低
                        file_issues.append({"type": "shift", "desc": f"标注位置剧烈漂移 IoU={best_iou:.2f}", "box": [p[1], p[2], p[3], p[4]]})
                        audit_report["bounding_shift"] += 1
                        
            if len(file_issues) > 0:
                audit_report["findings_by_file"][str(img_file)] = file_issues
                
        logger.info("[LabelCleaner] ====== 洗标审查报告 ======")
        logger.info(f" 潜在漏标计数:   {audit_report['missing_labels']}")
        logger.info(f" 疑似边缘漂移:   {audit_report['bounding_shift']}")
        logger.info(f" 纯粹手滑标注:   {audit_report['class_confusion']}")
        
        return audit_report
