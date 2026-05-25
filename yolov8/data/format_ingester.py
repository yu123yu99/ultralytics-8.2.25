#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
【多异构格式一键入库解析引擎 - Backend】
支持将 Pascal VOC (.xml) 和 COCO (.json) 零代码转换为 YOLO 标准 .txt 的引擎。
"""

import os
import json
import logging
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
        self.class_map = class_map or {}
        self._next_id = len(self.class_map)
        
    def _get_class_id(self, name: str) -> int:
        n = name.strip()
        if n not in self.class_map:
            self.class_map[n] = self._next_id
            self._next_id += 1
        return self.class_map[n]

    def _save_yolo_txt(self, bboxes: list, img_w: int, img_h: int, out_txt_path: Path):
        lines = []
        for box in bboxes:
            cls_id, xmin, ymin, xmax, ymax = box
            
            # 绝对转相对 (YOLO cx, cy, w, h)
            w = (xmax - xmin) / img_w
            h = (ymax - ymin) / img_h
            cx = (xmin + xmax) / 2.0 / img_w
            cy = (ymin + ymax) / 2.0 / img_h
            
            # 拦截越界
            cx = max(0.00001, min(0.99999, cx))
            cy = max(0.00001, min(0.99999, cy))
            w = max(0.00001, min(1.0, w))
            h = max(0.00001, min(1.0, h))
            
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            
        with open(out_txt_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))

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
                    name = obj.find('name').text
                    cid = self._get_class_id(name)
                    
                    bndbox = obj.find('bndbox')
                    xmin = float(bndbox.find('xmin').text)
                    ymin = float(bndbox.find('ymin').text)
                    xmax = float(bndbox.find('xmax').text)
                    ymax = float(bndbox.find('ymax').text)
                    
                    bboxes.append((cid, xmin, ymin, xmax, ymax))
                    
                if bboxes:
                    txt_path = p_out / (xf.stem + ".txt")
                    self._save_yolo_txt(bboxes, img_w, img_h, txt_path)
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
            
        # 构建 COCO category ID 的映射
        coco_cat_to_name = {}
        for cat in data.get('categories', []):
            coco_cat_to_name[cat['id']] = cat['name']
            
        # 预先登记 class_map 保留顺序
        for cname in coco_cat_to_name.values():
            self._get_class_id(cname)
            
        # 构建 image 缓存
        img_dict = {}
        for img in data.get('images', []):
            img_dict[img['id']] = {
                'file_name': img['file_name'],
                'width': img['width'],
                'height': img['height'],
                'boxes': []  # 装填 [(cid, xmin, ymin, xmax, ymax)]
            }
            
        # 解析 annotations (COCO box 是 [x, y, w, h])
        for ann in data.get('annotations', []):
            img_id = ann['image_id']
            if img_id not in img_dict:
                continue
                
            cat_id = ann['category_id']
            name = coco_cat_to_name.get(cat_id, "unknown")
            cid = self._get_class_id(name)
            
            x, y, w, h = ann['bbox']
            xmin, ymin, xmax, ymax = x, y, x + w, y + h
            
            img_dict[img_id]['boxes'].append((cid, xmin, ymin, xmax, ymax))
            
        success = 0
        for img_id, info in img_dict.items():
            if info['boxes']:
                stem = Path(info['file_name']).stem
                txt_path = p_out / f"{stem}.txt"
                self._save_yolo_txt(info['boxes'], info['width'], info['height'], txt_path)
                success += 1
                
        return {
            "success": success,
            "classes_detected": self.class_map,
            "out_dir": str(p_out)
        }
