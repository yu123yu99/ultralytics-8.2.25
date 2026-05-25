#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能自动标注引擎 (Auto-Labeling Engine)
利用已有模型自动生成数据集标注。
"""

import os
from pathlib import Path
import torch
from ultralytics import YOLO


class AutoLabeler:
    """自动化标注器"""

    def __init__(self, model_path: str, device: str = "cpu"):
        self.model = YOLO(model_path)
        self.device = device
        print(f"✓ 自动标注引擎已加载模型: {model_path} (Device: {device})")

    def run_on_folder(self, input_dir: str, output_dir: str, conf: float = 0.25):
        """对文件夹内的所有图片执行自动标注"""
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # 支持的图片格式
        valid_formats = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        img_files = [f for f in input_path.iterdir() if f.suffix.lower() in valid_formats]

        print(f"🚀 开始自动标注 {len(img_files)} 张图片...")

        for img_file in img_files:
            results = self.model.predict(str(img_file), conf=conf, device=self.device)
            self._save_yolo_labels(results[0], output_path / f"{img_file.stem}.txt")

    def _save_yolo_labels(self, result, output_txt_path: Path):
        """将推理结果转换为 YOLO 格式并保存"""
        if result.boxes is None or len(result.boxes) == 0:
            # 如果没检测到目标，创建一个空的 txt，或者直接跳过
            return

        with open(output_txt_path, "w", encoding="utf-8") as f:
            # 获取归一化的 xywh 坐标
            boxes = result.boxes.xywhn.cpu().numpy()
            cls = result.boxes.cls.cpu().numpy()

            for i in range(len(boxes)):
                class_id = int(cls[i])
                x, y, w, h = boxes[i]
                f.write(f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")


def example_usage():
    # 示例调用逻辑
    labeler = AutoLabeler("yolov8/weights/yolov8x.pt")
    labeler.run_on_folder("datasets/raw_images", "datasets/labels_auto")
