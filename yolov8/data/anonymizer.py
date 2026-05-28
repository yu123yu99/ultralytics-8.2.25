#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
【敏感数据自动脱敏引擎 - Data Anonymizer】
遵循 GDPR / 工业合规要求。在数据同步或导出前，自动识别并模糊化(Blur)敏感信息。
通常针对：人脸 (person)、车牌 (license plate)、甚至特定工位号。
"""

import cv2
import logging
import math
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

class DataAnonymizer:
    """提供高斯模糊脱敏功能"""
    
    def __init__(self, target_classes: Optional[List[int]] = None):
        """
        :param target_classes: 哪些类别的框需要脱敏（默认为 [0] 代表人）
        """
        self.target_classes = [0] if target_classes is None else list(target_classes)

    def _parse_detection_box(self, det: dict, width: int, height: int):
        try:
            cls_id = int(det.get("cls"))
        except (TypeError, ValueError):
            logger.debug("[Anonymizer] Skip detection with invalid class: %s", det)
            return None

        if cls_id not in self.target_classes:
            return None

        raw_box = det.get("box")
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
            logger.debug("[Anonymizer] Skip detection with invalid box: %s", det)
            return None

        try:
            coords = [float(v) for v in raw_box]
        except (TypeError, ValueError):
            logger.debug("[Anonymizer] Skip detection with non-numeric box: %s", det)
            return None

        if not all(math.isfinite(v) for v in coords):
            logger.debug("[Anonymizer] Skip detection with non-finite box: %s", det)
            return None

        x1, y1, x2, y2 = map(int, coords)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            return None

        return x1, y1, x2, y2

    def anonymize_image(self, img_path: str, detections: List[dict], output_path: str = None):
        """
        对整张图的敏感 ROI 执行模糊。
        :param detections: [{'box': [x1,y1,x2,y2], 'cls': 0, ...}, ...]
        """
        img = cv2.imread(img_path)
        if img is None: return False
        
        h, w, _ = img.shape
        count = 0
        
        for det in detections:
            parsed_box = self._parse_detection_box(det, w, h)
            if parsed_box is None:
                continue

            x1, y1, x2, y2 = parsed_box

            # 提取 ROI 
            roi = img[y1:y2, x1:x2]
            
            # 使用高斯模糊 (ksize 必须是奇数)
            ksize = max(15, (int(min(x2-x1, y2-y1) // 3) // 2 * 2 + 1))
            blurred_roi = cv2.GaussianBlur(roi, (ksize, ksize), 0)
            
            # 也可以叠加马赛克
            # res = cv2.resize(roi, (10, 10), interpolation=cv2.INTER_LINEAR)
            # blurred_roi = cv2.resize(res, (x2-x1, y2-y1), interpolation=cv2.INTER_NEAREST)
            
            img[y1:y2, x1:x2] = blurred_roi
            count += 1
            
        if count > 0:
            final_path = output_path or img_path
            cv2.imwrite(final_path, img)
            logger.info(f"[Anonymizer] 已完成脱敏抹除: {count} 个目标 ({Path(img_path).name})")
            return True
        return False

    def batch_process(self, dir_path: str, model, conf=0.5):
        """批量对目录下的所有图片进行敏感信息审计并脱敏"""
        p = Path(dir_path)
        exts = {'.jpg', '.jpeg', '.png', '.bmp'}
        files = [f for f in p.glob("**/*") if f.suffix.lower() in exts]
        
        logger.info(f"[Anonymizer] 启动大规模脱敏扫描: {dir_path}")
        
        for f in files:
            results = model(str(f), conf=conf, verbose=False)
            if not results: continue
            
            dets = []
            for box in results[0].boxes:
                dets.append({
                    'box': box.xyxy[0].cpu().numpy().tolist(),
                    'cls': int(box.cls.item())
                })
            
            if dets:
                self.anonymize_image(str(f), dets)
