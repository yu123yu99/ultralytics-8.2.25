#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自动化数据标注模块
提供半自动标注、主动学习集成、标注质量评估等功能
"""

import logging
import json
from collections.abc import Callable
from pathlib import Path
from typing import List, Dict, Any, Optional

from yolov8.core.raw_inference_runtime import (
    RawInferenceRuntime,
    load_raw_inference_runtime,
)
from yolov8.utils.data.image_extensions import iter_image_files
from yolov8.utils.inference_config import build_inference_params

logger = logging.getLogger(__name__)


class AutoAnnotation:
    """
    自动化数据标注器
    使用模型预测结果进行半自动标注
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
        logger: Optional[logging.Logger] = None,
        *,
        cfg: Any = None,
        model: Any = None,
        runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
    ):
        """
        初始化自动标注器

        Args:
            model_path: 模型路径（用于预测）
            confidence_threshold: 置信度阈值
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        self.cfg = cfg
        self.model_path = (
            str(model_path).strip() if model_path is not None else None
        )
        self._requested_model_path = model_path
        self.confidence_threshold = float(
            build_inference_params(cfg)["conf"]
            if confidence_threshold is None
            else confidence_threshold
        )
        self.model = model
        self._runtime_factory = runtime_factory
        self._runtime: RawInferenceRuntime | None = None

        if model_path is not None and self.model is None:
            self._load_model()

    def _load_model(self) -> None:
        """加载模型"""
        if self.model is not None:
            return
        try:
            runtime = load_raw_inference_runtime(
                self._requested_model_path,
                self.cfg,
                runtime_factory=self._runtime_factory,
            )
            self._runtime = runtime
            self.model = runtime
            self.model_path = runtime.active_model_path
            self.logger.info("模型已加载: %s", self.model_path)
        except Exception as e:
            self.logger.warning(f"加载模型失败: {e}")

    def close(self) -> None:
        """Release an internally owned inference runtime."""

        if self._runtime is not None:
            self._runtime.release()
            self._runtime = None
            self.model = None

    release = close

    def __enter__(self) -> "AutoAnnotation":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def annotate_image(
        self, image_path: str, output_format: str = "yolo", save_path: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """
        标注单张图像

        Args:
            image_path: 图像路径
            output_format: 输出格式 ('yolo', 'voc', 'coco')
            save_path: 保存路径（None则自动生成）

        Returns:
            标注结果字典
        """
        if self.model is None:
            self._load_model()
        if self.model is None:
            self.logger.error("模型未加载")
            return None

        try:
            # 预测
            results = self.model.predict(image_path, conf=self.confidence_threshold)

            if not results or len(results) == 0:
                return None

            result = results[0]

            # 提取检测结果
            annotations = []
            if hasattr(result, "boxes") and result.boxes is not None:
                for i in range(len(result.boxes)):
                    box = result.boxes[i]
                    cls_id = int(box.cls[0]) if hasattr(box, "cls") else -1
                    conf = float(box.conf[0]) if hasattr(box, "conf") else 0.0

                    if conf < self.confidence_threshold:
                        continue

                    # 获取边界框
                    if hasattr(box, "xyxy"):
                        xyxy = box.xyxy[0].cpu().numpy()
                        x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
                    else:
                        continue

                    class_name = result.names.get(cls_id, f"class_{cls_id}") if hasattr(result, "names") else "unknown"

                    annotations.append(
                        {"class_id": cls_id, "class_name": class_name, "confidence": conf, "bbox": [x1, y1, x2, y2]}
                    )

            # 转换为指定格式
            if output_format == "yolo":
                annotation_data = self._convert_to_yolo(image_path, annotations, save_path)
            elif output_format == "voc":
                annotation_data = self._convert_to_voc(image_path, annotations, save_path)
            elif output_format == "coco":
                annotation_data = self._convert_to_coco(image_path, annotations, save_path)
            else:
                annotation_data = {"annotations": annotations}

            return annotation_data

        except Exception as e:
            self.logger.error(f"标注图像失败 {image_path}: {e}")
            return None

    def _convert_to_yolo(self, image_path: str, annotations: List[Dict], save_path: Optional[str]) -> Dict[str, Any]:
        """转换为YOLO格式"""
        import cv2

        # 获取图像尺寸
        img = cv2.imread(image_path)
        if img is None:
            return {}

        img_height, img_width = img.shape[:2]

        # 生成标签文件路径
        if save_path is None:
            label_path = Path(image_path).with_suffix(".txt")
        else:
            label_path = Path(save_path)

        # 写入YOLO格式
        lines = []
        for ann in annotations:
            bbox = ann["bbox"]
            # 转换为归一化的中心点坐标和宽高
            center_x = ((bbox[0] + bbox[2]) / 2.0) / img_width
            center_y = ((bbox[1] + bbox[3]) / 2.0) / img_height
            width = (bbox[2] - bbox[0]) / img_width
            height = (bbox[3] - bbox[1]) / img_height

            lines.append(f"{ann['class_id']} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}\n")

        # 保存文件
        label_path.parent.mkdir(parents=True, exist_ok=True)
        with open(label_path, "w", encoding="utf-8") as f:
            f.writelines(lines)

        return {"format": "yolo", "label_path": str(label_path), "annotations": annotations}

    def _convert_to_voc(self, image_path: str, annotations: List[Dict], save_path: Optional[str]) -> Dict[str, Any]:
        """转换为VOC格式"""
        from xml.etree.ElementTree import Element, SubElement, tostring
        from defusedxml import minidom

        root = Element("annotation")
        SubElement(root, "filename").text = Path(image_path).name
        SubElement(root, "path").text = image_path

        for ann in annotations:
            obj = SubElement(root, "object")
            SubElement(obj, "name").text = ann["class_name"]
            SubElement(obj, "confidence").text = str(ann["confidence"])

            bndbox = SubElement(obj, "bndbox")
            bbox = ann["bbox"]
            SubElement(bndbox, "xmin").text = str(int(bbox[0]))
            SubElement(bndbox, "ymin").text = str(int(bbox[1]))
            SubElement(bndbox, "xmax").text = str(int(bbox[2]))
            SubElement(bndbox, "ymax").text = str(int(bbox[3]))

        # 格式化并保存
        xml_str = minidom.parseString(tostring(root)).toprettyxml(indent="  ")

        if save_path is None:
            xml_path = Path(image_path).with_suffix(".xml")
        else:
            xml_path = Path(save_path)

        xml_path.parent.mkdir(parents=True, exist_ok=True)
        with open(xml_path, "w", encoding="utf-8") as f:
            f.write(xml_str)

        return {"format": "voc", "xml_path": str(xml_path), "annotations": annotations}

    def _convert_to_coco(self, image_path: str, annotations: List[Dict], save_path: Optional[str]) -> Dict[str, Any]:
        """转换为COCO格式"""
        import cv2

        img = cv2.imread(image_path)
        if img is None:
            return {}

        img_height, img_width = img.shape[:2]

        coco_data = {
            "images": [{"id": 1, "file_name": Path(image_path).name, "width": img_width, "height": img_height}],
            "annotations": [],
            "categories": [],
        }

        # 添加类别
        class_ids = set(ann["class_id"] for ann in annotations)
        for cls_id in class_ids:
            class_name = next(
                (ann["class_name"] for ann in annotations if ann["class_id"] == cls_id), f"class_{cls_id}"
            )
            coco_data["categories"].append({"id": cls_id, "name": class_name})

        # 添加标注
        for i, ann in enumerate(annotations):
            bbox = ann["bbox"]
            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]

            coco_data["annotations"].append(
                {
                    "id": i + 1,
                    "image_id": 1,
                    "category_id": ann["class_id"],
                    "bbox": [bbox[0], bbox[1], width, height],
                    "area": width * height,
                    "iscrowd": 0,
                    "confidence": ann["confidence"],
                }
            )

        # 保存JSON
        if save_path is None:
            json_path = Path(image_path).with_suffix(".json")
        else:
            json_path = Path(save_path)

        json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(coco_data, f, indent=2, ensure_ascii=False)

        return {"format": "coco", "json_path": str(json_path), "data": coco_data}

    def batch_annotate(
        self,
        image_dir: str,
        output_dir: Optional[str] = None,
        output_format: str = "yolo",
        confidence_threshold: Optional[float] = None,
        batch_size: int = 100,  # ✅ 新增：批大小控制
    ) -> Dict[str, Any]:
        """
        批量标注（增强版：抗 OOM 与进度恢复）

        Args:
            image_dir: 图像目录
            output_dir: 输出目录
            output_format: 输出格式
            confidence_threshold: 置信度阈值
            batch_size: 每次处理的图像数量，之后会尝试清理显存
        """
        if confidence_threshold is not None:
            self.confidence_threshold = confidence_threshold

        image_dir = Path(image_dir)
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

        results = {"total": 0, "success": 0, "failed": 0, "annotations": []}
        image_files = iter_image_files(image_dir)
        results["total"] = len(image_files)

        import torch # 动态导入用于清理

        for i, image_file in enumerate(image_files):
            try:
                save_path = None
                if output_dir:
                    save_path = str(output_dir / image_file.stem)
                    ext = {"yolo": ".txt", "voc": ".xml", "coco": ".json"}.get(output_format, "")
                    save_path += ext

                annotation = self.annotate_image(str(image_file), output_format=output_format, save_path=save_path)

                if annotation:
                    results["success"] += 1
                    results["annotations"].append({"image": str(image_file), "annotation": annotation})
                else:
                    results["failed"] += 1

                # ✅ 定期清理显存
                if (i + 1) % batch_size == 0:
                    self.logger.info(f"Progress: {i+1}/{len(image_files)} - Clearing cache...")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            except Exception as e:
                self.logger.error(f"标注失败 {image_file}: {e}")
                results["failed"] += 1

        self.logger.info(f"批量标注完成: 成功 {results['success']}/{results['total']}")
        return results

    def evaluate_annotation_quality(self, annotation_path: str, image_path: str) -> Dict[str, Any]:
        """
        评估标注质量

        Args:
            annotation_path: 标注文件路径
            image_path: 图像路径

        Returns:
            质量评估结果
        """
        # 这里可以实现标注质量评估逻辑
        # 例如：检查边界框是否合理、类别是否正确等
        return {"quality_score": 0.0, "issues": []}
