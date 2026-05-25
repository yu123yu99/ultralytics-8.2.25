#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
【半监督伪标签打标与提纯引擎 - Backend】
利用强能力大模型（教师）对大规模无标签资产进行自动推理，并带有置信度截断/剔除边缘及超小物体策略，
最终以标准 YOLO '.txt' 格式落地，完成低成本数据翻倍。
"""

import os
import cv2
import logging
from pathlib import Path
from typing import List, Dict, Optional

# import ultralytics only when needed to save initial load time
try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

logger = logging.getLogger(__name__)

class PseudoLabeler:
    
    def __init__(self, model_path: str, device: str = "auto"):
        """
    :param model_path: 教师大模型路径 (例如 yolov8/weights/yolov8x.pt)
        """
        if YOLO is None:
            raise ImportError("请先运行 pip install ultralytics 以支持伪标签引擎。")
            
        self.model_path = model_path
        self.device = "" if device == "auto" else device
        logger.info(f"[PseudoLabeler] 正在唤醒重量级伪打标教师模型: {self.model_path}")
        self.model = YOLO(self.model_path)
        # 尝试将模型推至指定设备
        if self.device:
            self.model.to(self.device)

    def generate_yolo_labels(self, 
                             unlabeled_dir: str, 
                             output_labels_dir: Optional[str] = None,
                             conf_thres: float = 0.75,
                             min_box_area: int = 400,
                             ignore_edge_margin: int = 5,
                             imgsz: int = 640):
        """
        对指定目录图像进行大批量打标。
        
        :param unlabeled_dir: 未打标数据的文件夹
        :param output_labels_dir: 如果为空，则在原图同名的 labels 目录下生成
        :param conf_thres: 高置信度绝对防线，低于直接抛弃
        :param min_box_area: 像素级最小面积过滤，太小的可能是噪点
        :param ignore_edge_margin: 忽略靠近图像边缘 X 像素的截断物体（工业伪标大忌：标错截断图）
        :return: 成功标注的文件数量
        """
        input_path = Path(unlabeled_dir)
        if not input_path.exists():
            raise FileNotFoundError(f"目录不存在: {input_path}")
            
        if output_labels_dir:
            out_path = Path(output_labels_dir)
        else:
            # 默认同级目录下的 `pseudo_labels`
            out_path = input_path.parent / (input_path.name + "_pseudo_labels")
            
        out_path.mkdir(parents=True, exist_ok=True)
        
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        image_files = [f for f in input_path.glob("**/*") if f.is_file() and f.suffix.lower() in valid_exts]
        
        logger.info(f"[PseudoLabeler] 开始执行，共发现未标注素材: {len(image_files)} 张图，准备强力洗刷...")
        
        success_count = 0
        deleted_or_empty_count = 0
        
        for img_file in image_files:
            # 读取图片获取真实分辨率用于边缘防线检查
            img = cv2.imread(str(img_file))
            if img is None:
                continue
            h_img, w_img, _ = img.shape
            
            # 使用模型进行严格推理
            results = self.model(img, stream=False, verbose=False, imgsz=imgsz, conf=conf_thres)
            
            if not results or len(results[0].boxes) == 0:
                deleted_or_empty_count += 1
                continue
                
            res = results[0]
            boxes = res.boxes
            
            final_lines = []
            
            for i in range(len(boxes)):
                box = boxes[i]
                conf = box.conf.item()
                if conf < conf_thres:
                    continue
                    
                cls_id = int(box.cls.item())
                
                # 获取 xyxy 绝对坐标
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # 过滤1: 太小的噪点型盒子
                area = (x2 - x1) * (y2 - y1)
                if area < min_box_area:
                    continue
                    
                # 过滤2: 边缘截断风险（对于遮挡或截断的物体，伪标签往往不准）
                if (x1 <= ignore_edge_margin or y1 <= ignore_edge_margin or 
                    x2 >= (w_img - ignore_edge_margin) or y2 >= (h_img - ignore_edge_margin)):
                    continue
                    
                # 转换回 YOLO 相对格式中心坐标
                bw_n = (x2 - x1) / w_img
                bh_n = (y2 - y1) / h_img
                cx_n = (x1 + x2) / 2.0 / w_img
                cy_n = (y1 + y2) / 2.0 / h_img
                
                # 安全截断确保不越界
                cx_n = max(0.00001, min(0.99999, cx_n))
                cy_n = max(0.00001, min(0.99999, cy_n))
                bw_n = max(0.00001, min(1.0, bw_n))
                bh_n = max(0.00001, min(1.0, bh_n))
                
                final_lines.append(f"{cls_id} {cx_n:.6f} {cy_n:.6f} {bw_n:.6f} {bh_n:.6f}")
                
            if final_lines:
                # 只有确认保留下了强标签，才写入磁盘
                label_filename = img_file.stem + ".txt"
                label_filepath = out_path / label_filename
                
                with open(label_filepath, 'w', encoding='utf-8') as lf:
                    lf.write("\n".join(final_lines))
                success_count += 1
            else:
                deleted_or_empty_count += 1
                
        logger.info(f"[PseudoLabeler] 伪标注任务达成。")
        logger.info(f"生成包含置信物体的标签数: {success_count} 个文件 -> 路径: {out_path}")
        logger.info(f"被风控策略抛弃的无目标或只剩脏图: {deleted_or_empty_count} 个")
        
        return {
            "success": success_count,
            "empty_or_filtered": deleted_or_empty_count,
            "output_dir": str(out_path)
        }
