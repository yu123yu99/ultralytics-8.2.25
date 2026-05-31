#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
【多异构格式一键入库解析引擎 - Backend】
支持将 Pascal VOC (.xml) 和 COCO (.json) 零代码转换为 YOLO 标准 .txt 的引擎。
"""

import os
import json
import logging
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from tqdm import tqdm

logger = logging.getLogger(__name__)

class FormatIngester:
    
    def __init__(self, class_map: dict = None):
        """
        初始化格式转换引擎。
        :param class_map: 将字符串类别名映射为整数 ID。如果不传，引擎内部动态生成。
        """
        self.class_map = dict(class_map or {})
        self._next_id = self._next_available_class_id()

    def _next_available_class_id(self) -> int:
        used_ids = set()
        for value in self.class_map.values():
            try:
                used_ids.add(int(value))
            except (TypeError, ValueError):
                continue
        next_id = 0
        while next_id in used_ids:
            next_id += 1
        return next_id
        
    def _get_class_id(self, name: str) -> int:
        n = self._normalize_class_name(name)
        if n is None:
            raise ValueError("class name must be a non-empty string")
        if n not in self.class_map:
            used_ids = set()
            for value in self.class_map.values():
                try:
                    used_ids.add(int(value))
                except (TypeError, ValueError):
                    continue
            while self._next_id in used_ids:
                self._next_id += 1
            self.class_map[n] = self._next_id
            self._next_id += 1
        return int(self.class_map[n])

    @staticmethod
    def _normalize_class_name(name: str):
        if name is None:
            return None
        normalized = str(name).strip()
        return normalized or None

    @staticmethod
    def _safe_label_relative_path(file_name: str) -> Path:
        try:
            candidate = Path(str(file_name).strip()).with_suffix(".txt")
        except (TypeError, ValueError):
            return Path("unknown.txt")
        if not str(candidate) or candidate.is_absolute() or any(part == ".." for part in candidate.parts):
            return Path(candidate.name or "unknown.txt")
        return candidate

    @staticmethod
    def _record_list(value):
        return value if isinstance(value, list) else []

    @staticmethod
    def _normalize_yolo_box(box: list, img_w: int, img_h: int):
        if img_w <= 0 or img_h <= 0:
            return None

        try:
            cls_id, xmin, ymin, xmax, ymax = box
            cls_id = int(cls_id)
            xmin, ymin, xmax, ymax = (float(xmin), float(ymin), float(xmax), float(ymax))
        except (TypeError, ValueError):
            return None
        if cls_id < 0:
            return None

        coords = (xmin, ymin, xmax, ymax)
        if not all(math.isfinite(v) for v in coords):
            return None

        if xmin >= float(img_w) or ymin >= float(img_h) or xmax <= 0.0 or ymax <= 0.0:
            return None

        xmin = max(0.0, min(float(img_w), xmin))
        xmax = max(0.0, min(float(img_w), xmax))
        ymin = max(0.0, min(float(img_h), ymin))
        ymax = max(0.0, min(float(img_h), ymax))

        if xmax <= xmin or ymax <= ymin:
            return None

        box_w = (xmax - xmin) / img_w
        box_h = (ymax - ymin) / img_h
        cx = (xmin + xmax) / 2.0 / img_w
        cy = (ymin + ymax) / 2.0 / img_h

        return cls_id, cx, cy, box_w, box_h

    def _save_yolo_txt(self, bboxes: list, img_w: int, img_h: int, out_txt_path: Path):
        lines = []
        for box in bboxes:
            normalized = self._normalize_yolo_box(box, img_w, img_h)
            if normalized is None:
                continue

            cls_id, cx, cy, w, h = normalized
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            
        if not lines:
            return 0

        with open(out_txt_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))
        return len(lines)

    def _parse_voc_object(self, obj):
        name_node = obj.find('name')
        name = self._normalize_class_name(name_node.text if name_node is not None else None)
        if name is None:
            return None

        bndbox = obj.find('bndbox')
        if bndbox is None:
            return None

        try:
            xmin = float(bndbox.find('xmin').text)
            ymin = float(bndbox.find('ymin').text)
            xmax = float(bndbox.find('xmax').text)
            ymax = float(bndbox.find('ymax').text)
        except (AttributeError, TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in (xmin, ymin, xmax, ymax)):
            return None
        cid = self._get_class_id(name)
        return cid, xmin, ymin, xmax, ymax

    def convert_voc_to_yolo(self, xml_dir: str, out_label_dir: str):
        """解析 VOC XML 集合并批量导出格式"""
        p_xml = Path(xml_dir)
        p_out = Path(out_label_dir)
        p_out.mkdir(parents=True, exist_ok=True)
        
        xml_files = list(p_xml.glob("*.xml"))
        if not xml_files:
            return {"error": "指定目录未找到任何 XML 文件。"}
            
        logger.info(f"[Ingester] 开始解析 VOC 格式: 共发现 {len(xml_files)} 个标注。")
        success = 0
        
        for xf in xml_files:
            try:
                tree = ET.parse(str(xf))
                root = tree.getroot()
                
                size = root.find('size')
                img_w = int(size.find('width').text)
                img_h = int(size.find('height').text)
                
                if img_w <= 0 or img_h <= 0:
                    continue
                    
                bboxes = []
                for obj in root.findall('object'):
                    parsed = self._parse_voc_object(obj)
                    if parsed is not None:
                        bboxes.append(parsed)
                    
                if bboxes:
                    txt_path = p_out / (xf.stem + ".txt")
                    if self._save_yolo_txt(bboxes, img_w, img_h, txt_path):
                        success += 1
            except Exception as e:
                logger.warning(f"跳过污损文件 {xf.name}: {e}")
                
        return {
            "success": success,
            "classes_detected": self.class_map,
            "out_dir": str(p_out)
        }

    def convert_coco_to_yolo(self, json_path: str, out_label_dir: str):
        """解析单个 COCO JSON (如 instances_train.json) 导出为大量 TXT"""
        p_out = Path(out_label_dir)
        p_out.mkdir(parents=True, exist_ok=True)
        
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            return {"error": f"JSON解析失败: {e}"}
        if not isinstance(data, dict):
            return {"error": "COCO JSON root must be an object"}
            
        # 构建 COCO category ID 的映射
        coco_cat_to_name = {}
        for cat in self._record_list(data.get('categories', [])):
            if not isinstance(cat, dict):
                continue
            if "id" not in cat or "name" not in cat:
                continue
            name = self._normalize_class_name(cat["name"])
            if name is None:
                continue
            coco_cat_to_name[cat["id"]] = name
            
        # 预先登记 class_map 保留顺序
        for cname in coco_cat_to_name.values():
            self._get_class_id(cname)
            
        # 构建 image 缓存
        img_dict = {}
        for img in self._record_list(data.get('images', [])):
            if not isinstance(img, dict):
                continue
            if not all(key in img for key in ("id", "file_name", "width", "height")):
                continue
            if not str(img.get("file_name", "")).strip():
                continue
            try:
                img_width = int(img["width"])
                img_height = int(img["height"])
            except (TypeError, ValueError):
                continue
            if img_width <= 0 or img_height <= 0:
                continue
            img_dict[img['id']] = {
                'file_name': img['file_name'],
                'width': img_width,
                'height': img_height,
                'boxes': []  # 装填 [(cid, xmin, ymin, xmax, ymax)]
            }
            
        # 解析 annotations (COCO box 是 [x, y, w, h])
        for ann in self._record_list(data.get('annotations', [])):
            if not isinstance(ann, dict):
                continue
            img_id = ann.get('image_id')
            if img_id not in img_dict:
                continue
                
            cat_id = ann.get('category_id')
            name = coco_cat_to_name.get(cat_id)
            if name is None:
                continue
            cid = self._get_class_id(name)
            
            bbox = ann.get('bbox')
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue
            try:
                x, y, w, h = (float(v) for v in bbox)
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
                continue
            xmin, ymin, xmax, ymax = x, y, x + w, y + h
            
            img_dict[img_id]['boxes'].append((cid, xmin, ymin, xmax, ymax))
            
        success = 0
        used_paths = set()
        for img_id, info in img_dict.items():
            if info['boxes']:
                rel_path = self._safe_label_relative_path(info['file_name'])
                txt_path = p_out / rel_path
                if txt_path in used_paths:
                    txt_path = txt_path.with_name(f"{txt_path.stem}_{img_id}{txt_path.suffix}")
                txt_path.parent.mkdir(parents=True, exist_ok=True)
                if self._save_yolo_txt(info['boxes'], info['width'], info['height'], txt_path):
                    used_paths.add(txt_path)
                    success += 1
                
        return {
            "success": success,
            "classes_detected": self.class_map,
            "out_dir": str(p_out)
        }
