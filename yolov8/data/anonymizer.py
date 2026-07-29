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
from collections.abc import Callable
from typing import List, Optional

from yolov8.utils.data.image_extensions import iter_image_files

logger = logging.getLogger(__name__)

class DataAnonymizer:
    """提供高斯模糊脱敏功能"""
    
    def __init__(self, target_classes: Optional[List[int]] = None):
        """
        :param target_classes: 哪些类别的框需要脱敏（默认为 [0] 代表人）
        """
        self.target_classes = self._normalize_target_classes(target_classes)

    @staticmethod
    def _normalize_target_classes(target_classes: Optional[List[int]]) -> List[int]:
        if target_classes is None:
            return [0]
        normalized = []
        for cls_id in target_classes:
            try:
                normalized.append(int(cls_id))
            except (TypeError, ValueError):
                logger.debug("[Anonymizer] Skip invalid target class: %s", cls_id)
        return normalized

    def _parse_detection_box(self, det: dict, width: int, height: int):
        try:
            cls_id = int(det.get("cls"))
        except (TypeError, ValueError):
            logger.debug("[Anonymizer] Skip detection with invalid class: %s", det)
            return None

        if cls_id not in self.target_classes:
            return None

        raw_box = det.get("box", det.get("bbox"))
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

        x1, y1, x2, y2 = coords
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        x1, y1 = max(0, int(math.floor(x1))), max(0, int(math.floor(y1)))
        x2, y2 = min(width, int(math.ceil(x2))), min(height, int(math.ceil(y2)))
        if x2 <= x1 or y2 <= y1:
            return None

        return x1, y1, x2, y2

    def anonymize_image(self, img_path: str, detections: List[dict], output_path: str = None):
        """
        对整张图的敏感 ROI 执行模糊。
        :param detections: [{'box': [x1,y1,x2,y2], 'cls': 0, ...}, ...]
        """
        img = cv2.imread(img_path)
        if img is None:
            logger.warning("[Anonymizer] Image read failed: %s", img_path)
            return False
        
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
            final_path = Path(output_path or img_path)
            final_path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(final_path), img):
                logger.warning("[Anonymizer] Image write failed: %s", final_path)
                return False
            logger.info(f"[Anonymizer] 已完成脱敏抹除: {count} 个目标 ({Path(img_path).name})")
            return True
        return False

    def batch_process(
        self,
        dir_path: str,
        model,
        conf=0.5,
        should_cancel: Callable[[], bool] | None = None,
    ):
        """批量对目录下的所有图片进行敏感信息审计并脱敏"""
        p = Path(dir_path)
        if not p.exists() or not p.is_dir():
            logger.warning("[Anonymizer] Directory not found: %s", dir_path)
            return {"processed": 0, "failed": 0, "total": 0}
        files = iter_image_files(p, recursive=True)
        
        logger.info(f"[Anonymizer] 启动大规模脱敏扫描: {dir_path}")
        
        processed = 0
        failed = 0

        for f in files:
            if should_cancel is not None and should_cancel():
                break
            try:
                results = model(str(f), conf=conf, verbose=False)
            except Exception as exc:
                failed += 1
                logger.warning("[Anonymizer] Model inference failed for %s: %s", f, exc)
                continue
            if should_cancel is not None and should_cancel():
                break
            if not results:
                continue
            
            dets = []
            boxes = getattr(results[0], "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                try:
                    dets.append({
                        'box': box.xyxy[0].cpu().numpy().tolist(),
                        'cls': int(box.cls.item())
                    })
                except Exception as exc:
                    failed += 1
                    logger.debug("[Anonymizer] Skip malformed model box for %s: %s", f, exc)
            
            if dets:
                if self.anonymize_image(str(f), dets):
                    processed += 1

        return {"processed": processed, "failed": failed, "total": len(files)}
