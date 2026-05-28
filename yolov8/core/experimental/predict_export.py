#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
预测结果导出子模块

从 `core/predict.py` 中拆分出的导出逻辑，用于减小核心文件体积并保持接口不变。
"""
from datetime import datetime
from pathlib import Path
from typing import Any, List

from yolov8.utils.common.error_management import handle_file_errors
from yolov8.utils.common.file import ensure_file_exists

from yolov8.utils.config_validator import load_config  # 保留以便需要时扩展
from yolov8.utils.common.standardized_logger import get_logger

logger = get_logger(__name__)


@handle_file_errors
def export_results(
    results: Any,
    model_path: str,
    source: str,
    export_format: str,
    config: Any,
    logger: Any,
    path_helper: Any,
) -> bool:
    """
    导出检测结果到指定格式

    该函数保持与原 `core.predict.export_results` 相同的签名，供预测主流程调用。
    """
    from pathlib import Path

    # 确定输出路径
    if path_helper is None:
        logger.error("路径管理器未初始化")
        return False
    output_dir = Path(path_helper.get_predict_output_dir())
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    source_path = Path(source)
    source_name = source_path.stem if source_path.is_file() else "batch"

    # 处理单个或多个结果
    results_list = results if isinstance(results, list) else [results]

    try:
        fmt = export_format.lower()
        if fmt == "csv":
            output_path = output_dir / f"detections_{source_name}_{timestamp}.csv"
            return export_to_csv(results_list, output_path, logger)
        elif fmt == "json":
            output_path = output_dir / f"detections_{source_name}_{timestamp}.json"
            return export_to_json(results_list, output_path, model_path, source, logger)
        elif fmt == "excel":
            output_path = output_dir / f"detections_{source_name}_{timestamp}.xlsx"
            return export_to_excel(results_list, output_path, model_path, source, logger)
        elif fmt == "xml":
            output_path = output_dir / f"detections_{source_name}_{timestamp}.xml"
            return export_to_xml(results_list, output_path, model_path, source, logger)
        elif fmt == "yolo":
            output_path = output_dir / f"detections_{source_name}_{timestamp}"
            return export_to_yolo(results_list, output_path, model_path, source, logger)
        else:
            logger.warning(f"不支持的导出格式: {export_format}")
            return False
    except Exception as e:
        logger.error(f"导出失败: {e}", exc_info=True)
        return False


def export_to_csv(results_list: List[Any], output_path: Path, logger: Any) -> bool:
    """导出为CSV格式"""
    try:
        import csv

        rows = []
        for result in results_list:
            if result is None:
                continue

            image_path = result.path if hasattr(result, "path") else "unknown"

            if hasattr(result, "boxes") and result.boxes is not None:
                boxes = result.boxes
                for i in range(len(boxes)):
                    box = boxes[i]
                    cls_id = int(box.cls[0]) if hasattr(box, "cls") else -1
                    conf = float(box.conf[0]) if hasattr(box, "conf") else 0.0

                    class_name = result.names.get(cls_id, f"class_{cls_id}") if hasattr(result, "names") else "unknown"

                    if hasattr(box, "xyxy"):
                        xyxy = box.xyxy[0].cpu().numpy()
                        x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
                    else:
                        x1 = y1 = x2 = y2 = 0.0

                    rows.append(
                        {
                            "image_path": image_path,
                            "class_id": cls_id,
                            "class_name": class_name,
                            "confidence": conf,
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                            "width": x2 - x1,
                            "height": y2 - y1,
                            "area": (x2 - x1) * (y2 - y1),
                        }
                    )
            else:
                # 没有检测框
                rows.append(
                    {
                        "image_path": image_path,
                        "class_id": -1,
                        "class_name": "",
                        "confidence": 0.0,
                        "x1": 0.0,
                        "y1": 0.0,
                        "x2": 0.0,
                        "y2": 0.0,
                        "width": 0.0,
                        "height": 0.0,
                        "area": 0.0,
                    }
                )

        if not rows:
            logger.warning("没有检测结果可导出")
            return False

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        logger.info(f"✓ 已导出 {len(rows)} 行数据到CSV: {output_path}")
        return True

    except Exception as e:
        logger.error(f"导出CSV失败: {e}")
        return False


def export_to_json(results_list: List[Any], output_path: Path, model_path: str, source: str, logger: Any) -> bool:
    """导出为JSON格式"""
    try:
        import json

        export_data = {
            "export_time": datetime.now().isoformat(),
            "model_path": model_path,
            "source": source,
            "total_images": len(results_list),
            "detections": [],
        }

        for result in results_list:
            if result is None:
                continue

            image_path = result.path if hasattr(result, "path") else "unknown"
            detection_data = {
                "image_path": image_path,
                "boxes": [],
            }

            if hasattr(result, "boxes") and result.boxes is not None:
                boxes = result.boxes
                for i in range(len(boxes)):
                    box = boxes[i]
                    cls_id = int(box.cls[0]) if hasattr(box, "cls") else -1
                    conf = float(box.conf[0]) if hasattr(box, "conf") else 0.0

                    class_name = result.names.get(cls_id, f"class_{cls_id}") if hasattr(result, "names") else "unknown"

                    if hasattr(box, "xyxy"):
                        xyxy = box.xyxy[0].cpu().numpy()
                        bbox = [float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])]
                    else:
                        bbox = [0.0, 0.0, 0.0, 0.0]

                    detection_data["boxes"].append(
                        {
                            "class_id": cls_id,
                            "class_name": class_name,
                            "confidence": conf,
                            "bbox": bbox,
                        }
                    )

            export_data["detections"].append(detection_data)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2, default=str)

        logger.info(f"✓ 已导出检测结果到JSON: {output_path}")
        return True

    except Exception as e:
        logger.error(f"导出JSON失败: {e}")
        return False


def export_to_excel(results_list: List[Any], output_path: Path, model_path: str, source: str, logger: Any) -> bool:
    """导出为Excel格式"""
    try:
        # ✅ 统一可选依赖处理：使用safe_import
        from yolov8.utils.unified_error_handler import safe_import

        pandas_module = safe_import("pandas", "pandas", logger)
        if pandas_module is None:
            logger.error("导出Excel需要pandas库，请安装: pip install pandas openpyxl")
            return False

        pd = pandas_module

        rows = []
        for result in results_list:
            if result is None:
                continue

            image_path = result.path if hasattr(result, "path") else "unknown"

            if hasattr(result, "boxes") and result.boxes is not None:
                boxes = result.boxes
                for i in range(len(boxes)):
                    box = boxes[i]
                    cls_id = int(box.cls[0]) if hasattr(box, "cls") else -1
                    conf = float(box.conf[0]) if hasattr(box, "conf") else 0.0

                    class_name = result.names.get(cls_id, f"class_{cls_id}") if hasattr(result, "names") else "unknown"

                    if hasattr(box, "xyxy"):
                        xyxy = box.xyxy[0].cpu().numpy()
                        x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
                    else:
                        x1 = y1 = x2 = y2 = 0.0

                    rows.append(
                        {
                            "图片路径": image_path,
                            "类别ID": cls_id,
                            "类别名称": class_name,
                            "置信度": conf,
                            "左上角X": x1,
                            "左上角Y": y1,
                            "右下角X": x2,
                            "右下角Y": y2,
                            "宽度": x2 - x1,
                            "高度": y2 - y1,
                            "面积": (x2 - x1) * (y2 - y1),
                        }
                    )
            else:
                rows.append(
                    {
                        "图片路径": image_path,
                        "类别ID": -1,
                        "类别名称": "",
                        "置信度": 0.0,
                        "左上角X": 0.0,
                        "左上角Y": 0.0,
                        "右下角X": 0.0,
                        "右下角Y": 0.0,
                        "宽度": 0.0,
                        "高度": 0.0,
                        "面积": 0.0,
                    }
                )

        if not rows:
            logger.warning("没有检测结果可导出")
            return False

        df = pd.DataFrame(rows)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_excel(output_path, index=False, engine="openpyxl")

        logger.info(f"✓ 已导出 {len(rows)} 行数据到Excel: {output_path}")
        return True

    except Exception as e:
        logger.error(f"导出Excel失败: {e}")
        return False


def export_to_xml(results_list: List[Any], output_path: Path, model_path: str, source: str, logger: Any) -> bool:
    """导出为XML格式（PASCAL VOC格式）"""
    try:
        from xml.etree.ElementTree import Element, SubElement, tostring
        from xml.dom import minidom

        root = Element("annotations")

        for result in results_list:
            if result is None:
                continue

            image_path = result.path if hasattr(result, "path") else "unknown"
            image_name = Path(image_path).name

            annotation = SubElement(root, "annotation")
            SubElement(annotation, "folder").text = str(Path(image_path).parent)
            SubElement(annotation, "filename").text = image_name
            SubElement(annotation, "path").text = image_path
            SubElement(annotation, "source").text = source
            SubElement(annotation, "model").text = model_path

            if hasattr(result, "boxes") and result.boxes is not None:
                boxes = result.boxes
                for i in range(len(boxes)):
                    box = boxes[i]
                    cls_id = int(box.cls[0]) if hasattr(box, "cls") else -1
                    conf = float(box.conf[0]) if hasattr(box, "conf") else 0.0

                    class_name = result.names.get(cls_id, f"class_{cls_id}") if hasattr(result, "names") else "unknown"

                    if hasattr(box, "xyxy"):
                        xyxy = box.xyxy[0].cpu().numpy()
                        x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
                    else:
                        continue

                    object_elem = SubElement(annotation, "object")
                    SubElement(object_elem, "name").text = class_name
                    SubElement(object_elem, "pose").text = "Unspecified"
                    SubElement(object_elem, "truncated").text = "0"
                    SubElement(object_elem, "difficult").text = "0"
                    SubElement(object_elem, "confidence").text = str(conf)

                    bndbox = SubElement(object_elem, "bndbox")
                    SubElement(bndbox, "xmin").text = str(int(x1))
                    SubElement(bndbox, "ymin").text = str(int(y1))
                    SubElement(bndbox, "xmax").text = str(int(x2))
                    SubElement(bndbox, "ymax").text = str(int(y2))

        # 格式化XML
        xml_str = minidom.parseString(tostring(root)).toprettyxml(indent="  ")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(xml_str)

        logger.info(f"✓ 已导出检测结果到XML: {output_path}")
        return True

    except Exception as e:
        logger.error(f"导出XML失败: {e}")
        return False


def export_to_yolo(results_list: List[Any], output_dir: Path, model_path: str, source: str, logger: Any) -> bool:
    """导出为YOLO格式（每张图片一个txt文件）"""
    try:
        output_dir.mkdir(parents=True, exist_ok=True)

        exported_count = 0

        for result in results_list:
            if result is None:
                continue

            image_path = result.path if hasattr(result, "path") else "unknown"
            image_name = Path(image_path).name
            label_file = output_dir / f"{Path(image_name).stem}.txt"

            # 推断图像大小
            if hasattr(result, "orig_shape"):
                img_height, img_width = result.orig_shape[:2]
            else:
                # 如果没有原始形状信息，则跳过
                logger.warning(f"结果中缺少 orig_shape 信息，跳过: {image_path}")
                continue
            if img_width <= 0 or img_height <= 0:
                logger.warning(f"结果中的 orig_shape 无效，跳过: {image_path}")
                continue

            lines = []

            if hasattr(result, "boxes") and result.boxes is not None:
                boxes = result.boxes
                for i in range(len(boxes)):
                    box = boxes[i]
                    cls_id = int(box.cls[0]) if hasattr(box, "cls") else -1

                    if hasattr(box, "xyxy"):
                        xyxy = box.xyxy[0].cpu().numpy()
                        x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
                    else:
                        continue

                    # 转换为YOLO格式（归一化的中心点坐标和宽高）
                    center_x = ((x1 + x2) / 2.0) / img_width
                    center_y = ((y1 + y2) / 2.0) / img_height
                    width = (x2 - x1) / img_width
                    height = (y2 - y1) / img_height

                    # YOLO格式: class_id center_x center_y width height
                    lines.append(f"{cls_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}\n")

            # 写入标签文件
            with open(label_file, "w", encoding="utf-8") as f:
                f.writelines(lines)

            exported_count += 1

        logger.info(f"✓ 已导出 {exported_count} 个YOLO格式标签文件到: {output_dir}")
        return exported_count > 0

    except Exception as e:
        logger.error(f"导出YOLO格式失败: {e}")
        return False
