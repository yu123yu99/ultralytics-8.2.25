#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集质量检查模块
提供标注一致性检查、类别分布分析、异常样本检测等功能
"""

import cv2
import numpy as np
import logging
import random
import os
from typing import Dict, List, Optional, Any
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

from yolov8.utils.data.image_extensions import (
    index_image_files_by_stem,
    iter_image_files,
)


class DatasetQualityChecker:
    """
    数据集质量检查器
    检查数据集质量并提供改进建议
    """

    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        classes_file: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
    ):
        """
        初始化质量检查器

        Args:
            images_dir: 图像目录
            labels_dir: 标签目录
            classes_file: 类别文件路径
            logger: 日志记录器
        """
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.logger = logger or logging.getLogger(__name__)

        # 加载类别
        self.classes = []
        if classes_file and Path(classes_file).exists():
            with open(classes_file, "r", encoding="utf-8") as f:
                self.classes = [line.strip() for line in f if line.strip()]
        elif Path("data/classes.txt").exists():
            with open("data/classes.txt", "r", encoding="utf-8") as f:
                self.classes = [line.strip() for line in f if line.strip()]

        # 统计信息
        self._total_checks = 0
        self._total_errors_found = 0
        self._total_warnings_found = 0

    def _image_files(self) -> List[Path]:
        return iter_image_files(self.images_dir)

    def _image_files_by_stem(self) -> Dict[str, Path]:
        return index_image_files_by_stem(self.images_dir)

    def check_dataset_quality(
        self,
        check_annotations: bool = True,
        check_images: bool = True,
        check_distribution: bool = True,
        check_anomalies: bool = True,
        auto_fix: bool = False,
        sample_ratio: float = 1.0,
        sample_method: str = "random",
        parallel: bool = True,
        max_workers: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        全面检查数据集质量

        Args:
            check_annotations: 是否检查标注
            check_images: 是否检查图像
            check_distribution: 是否检查类别分布
            check_anomalies: 是否检查异常样本
            auto_fix: 是否自动修复错误
            sample_ratio: 采样比例 (0.0-1.0), 1.0表示检查全部
            sample_method: 采样方法 ('random'随机采样, 'stratified'分层采样)
            parallel: 是否使用并行处理
            max_workers: 最大并行worker数量 (None表示自动)

        Returns:
            质量检查结果字典
        """
        self._total_checks += 1
        self.logger.info("=" * 60)
        self.logger.info("开始数据集质量检查...")
        self.logger.info("=" * 60)

        results = {
            "overall_score": 100.0,
            "checks": {},
            "errors": [],
            "warnings": [],
            "statistics": {},
            "recommendations": [],
        }

        # 1. 检查标注一致性
        if check_annotations:
            self.logger.info("检查标注一致性...")
            annotation_result = self._check_annotation_consistency(auto_fix)
            results["checks"]["annotations"] = annotation_result
            results["errors"].extend(annotation_result.get("errors", []))
            results["warnings"].extend(annotation_result.get("warnings", []))
            self._total_errors_found += len(annotation_result.get("errors", []))
            self._total_warnings_found += len(annotation_result.get("warnings", []))

        # 2. 检查图像质量
        if check_images:
            self.logger.info("检查图像质量...")
            image_result = self._check_image_quality(
                sample_ratio=sample_ratio,
                sample_method=sample_method,
                parallel=parallel,
                max_workers=max_workers,
            )
            results["checks"]["images"] = image_result
            results["errors"].extend(image_result.get("errors", []))
            results["warnings"].extend(image_result.get("warnings", []))
            self._total_errors_found += len(image_result.get("errors", []))
            self._total_warnings_found += len(image_result.get("warnings", []))

        # 3. 检查类别分布
        if check_distribution:
            self.logger.info("检查类别分布...")
            distribution_result = self._check_class_distribution()
            results["checks"]["distribution"] = distribution_result
            results["warnings"].extend(distribution_result.get("warnings", []))
            results["statistics"]["class_distribution"] = distribution_result.get(
                "statistics", {}
            )
            self._total_warnings_found += len(distribution_result.get("warnings", []))

        # 4. 检查异常样本
        if check_anomalies:
            self.logger.info("检查异常样本...")
            anomaly_result = self._check_anomalies()
            results["checks"]["anomalies"] = anomaly_result
            results["warnings"].extend(anomaly_result.get("warnings", []))
            self._total_warnings_found += len(anomaly_result.get("warnings", []))

        # 重构计算总体评分的逻辑：防止警告数量过多直接变 0 分
        image_count = len(self._image_files())
        total_items = max(1, image_count)
        error_ratio = min(1.0, len(results["errors"]) / total_items)
        warning_ratio = min(1.0, len(results["warnings"]) / total_items)

        # 错误扣分权重占60%，警告扣分权重占40%。100 - (错误比例*60) - (警告比例*40)
        # 用 max 防止溢出。增加一定的扣分上限（比如全错最低得0分）
        base_score = 100.0 - (error_ratio * 80.0) - (warning_ratio * 20.0)
        results["overall_score"] = max(0.0, min(100.0, base_score))

        # 生成建议
        results["recommendations"] = self._generate_recommendations(results)

        # 生成统计信息
        results["statistics"].update(
            {
                "total_images": image_count,
                "total_labels": len(list(self.labels_dir.glob("*.txt"))),
                "total_errors": len(results["errors"]),
                "total_warnings": len(results["warnings"]),
                "overall_score": results["overall_score"],
            }
        )

        self.logger.info("=" * 60)
        self.logger.info(f"质量检查完成！总体评分: {results['overall_score']:.1f}/100")
        self.logger.info(
            f"发现 {len(results['errors'])} 个错误，{len(results['warnings'])} 个警告"
        )
        self.logger.info("=" * 60)

        return results

    def _check_annotation_consistency(self, auto_fix: bool = False) -> Dict[str, Any]:
        """检查标注一致性"""
        errors = []
        warnings = []
        fixed = []

        label_files = list(self.labels_dir.glob("*.txt"))
        matched_pairs = 0
        unmatched_labels = []
        unmatched_images = []

        # 检查图像和标签匹配
        image_files = self._image_files_by_stem()

        for label_file in label_files:
            if label_file.stem not in image_files:
                unmatched_labels.append(str(label_file))
                warnings.append(f"标签文件没有对应的图像: {label_file.name}")
                if auto_fix:
                    # 没有图像的标签直接移动到临时目录，避免干扰训练
                    try:
                        temp_dir = self.labels_dir / "unmatched_labels"
                        temp_dir.mkdir(parents=True, exist_ok=True)
                        target = temp_dir / label_file.name
                        label_file.rename(target)
                        fixed.append(f"已移动无图像的标签文件: {label_file.name}")
                    except Exception as e:
                        warnings.append(f"无法移动无图像标签 {label_file.name}: {e}")

        for img_stem, img_file in image_files.items():
            label_file = self.labels_dir / f"{img_stem}.txt"
            if not label_file.exists():
                unmatched_images.append(str(img_file))
                warnings.append(f"图像文件没有对应的标签: {img_file.name}")
                if auto_fix:
                    try:
                        # 为缺失标签创建空文件，避免训练报错
                        label_file.touch()
                        fixed.append(f"为图像创建空标签文件: {label_file.name}")
                    except Exception as e:
                        warnings.append(f"创建空标签失败 {label_file.name}: {e}")
            else:
                matched_pairs += 1

        # 检查标注格式
        for label_file in label_files:
            try:
                with open(label_file, "r", encoding="utf-8") as f:
                    lines = f.readlines()

                for line_num, line in enumerate(lines, 1):
                    stripped_line = line.strip()
                    if not stripped_line:
                        continue

                    parts = stripped_line.split()
                    if len(parts) != 5:
                        errors.append(
                            f"{label_file.name}:{line_num} 格式错误（应为5个值）"
                        )
                        continue

                    try:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])

                        # 检查类别ID
                        if self.classes and class_id >= len(self.classes):
                            if auto_fix:
                                # 将越界类别修正为最后一个合法类别
                                class_id = len(self.classes) - 1
                                parts[0] = str(class_id)
                                fixed.append(
                                    f"{label_file.name}:{line_num} 类别ID已修正为 {class_id}"
                                )
                            else:
                                errors.append(
                                    f"{label_file.name}:{line_num} 类别ID {class_id} 超出范围（最大: {len(self.classes) - 1}）"
                                )

                        # 检查坐标范围
                        if not (
                            0 <= x_center <= 1
                            and 0 <= y_center <= 1
                            and 0 <= width <= 1
                            and 0 <= height <= 1
                        ):
                            if auto_fix:
                                # 自动修复
                                x_center = max(0, min(1, x_center))
                                y_center = max(0, min(1, y_center))
                                width = max(0, min(1, width))
                                height = max(0, min(1, height))
                                parts = [
                                    str(class_id),
                                    f"{x_center:.6f}",
                                    f"{y_center:.6f}",
                                    f"{width:.6f}",
                                    f"{height:.6f}",
                                ]
                                lines[line_num - 1] = " ".join(parts) + "\n"
                                fixed.append(f"{label_file.name}:{line_num} 坐标已修复")
                            else:
                                errors.append(
                                    f"{label_file.name}:{line_num} 坐标超出范围 [0,1]"
                                )

                        # 检查边界框大小
                        if width < 0.01 or height < 0.01:
                            warnings.append(
                                f"{label_file.name}:{line_num} 边界框过小（可能标注错误）"
                            )

                        if width > 0.95 or height > 0.95:
                            warnings.append(
                                f"{label_file.name}:{line_num} 边界框过大（可能标注错误）"
                            )

                    except ValueError as e:
                        errors.append(f"{label_file.name}:{line_num} 数值解析错误: {e}")

            except Exception as e:
                errors.append(f"{label_file.name} 读取失败: {e}")
                continue

            # 如果做了修复，写回文件
            if auto_fix and fixed:
                try:
                    with open(label_file, "w", encoding="utf-8") as f:
                        f.writelines(lines)
                except Exception as e:
                    warnings.append(f"写回修复后的标签失败 {label_file.name}: {e}")

        return {
            "matched_pairs": matched_pairs,
            "unmatched_labels": len(unmatched_labels),
            "unmatched_images": len(unmatched_images),
            "errors": errors,
            "warnings": warnings,
            "fixed": fixed,
            "is_valid": len(errors) == 0,
        }

    def _check_image_quality(
        self,
        sample_ratio: float = 1.0,
        sample_method: str = "random",
        parallel: bool = True,
        max_workers: Optional[int] = None,
    ) -> Dict[str, Any]:
        """检查图像质量(支持采样和并行化)"""
        errors = []
        warnings = []

        # 获取所有图像文件
        image_files = self._image_files()
        total_images = len(image_files)
        sampled_images = image_files

        # 采样处理
        if sample_ratio < 1.0 and total_images > 0:
            sample_size = min(total_images, max(1, int(total_images * sample_ratio)))

            if sample_method == "random":
                # 随机采样
                sampled_images = random.sample(image_files, sample_size)
                self.logger.info(f"随机采样: {sample_size}/{total_images} 张图像")
            elif sample_method == "stratified":
                # 分层采样(按文件大小分层)
                sampled_images = self._stratified_sample_images(
                    image_files, sample_ratio
                )
                self.logger.info(
                    f"分层采样: {len(sampled_images)}/{total_images} 张图像"
                )
            else:
                sampled_images = random.sample(image_files, sample_size)
                self.logger.info(f"默认随机采样: {sample_size}/{total_images} 张图像")
        corrupted_images = []
        invalid_format_images = []
        size_stats = []

        # 并行或顺序处理
        if parallel and len(sampled_images) > 10:
            # 使用进程池并行处理 (对于 CPU 密集型编解码任务效果更佳)
            max_workers = max_workers or min(os.cpu_count() or 4, 8)
            self.logger.info(f"使用 {max_workers} 个进程进行并行检查...")

            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                # 提交所有任务
                future_to_file = {
                    executor.submit(self._check_single_image, img_file): img_file
                    for img_file in sampled_images
                }

                # 使用tqdm显示进度
                for future in tqdm(
                    as_completed(future_to_file),
                    total=len(sampled_images),
                    desc="检查图像",
                ):
                    img_file = future_to_file[future]
                    try:
                        result = future.result()
                        if result:
                            if result.get("error"):
                                errors.append(result["error"])
                                corrupted_images.append(str(img_file))
                            if result.get("warning"):
                                warnings.append(result["warning"])
                            if result.get("size"):
                                size_stats.append(result["size"])
                    except Exception as e:
                        errors.append(f"处理 {img_file.name} 时出错: {e}")
                        corrupted_images.append(str(img_file))
        else:
            # 顺序处理
            for img_file in tqdm(sampled_images, desc="检查图像"):
                result = self._check_single_image(img_file)
                if result:
                    if result.get("error"):
                        errors.append(result["error"])
                        corrupted_images.append(str(img_file))
                    if result.get("warning"):
                        warnings.append(result["warning"])
                    if result.get("size"):
                        size_stats.append(result["size"])

        # 统计图像尺寸
        if size_stats:
            avg_width = np.mean([s[0] for s in size_stats])
            avg_height = np.mean([s[1] for s in size_stats])
            min_size = min([min(s) for s in size_stats])
            max_size = max([max(s) for s in size_stats])
        else:
            avg_width = avg_height = min_size = max_size = 0

        return {
            "total_images": total_images,
            "checked_images": len(sampled_images),
            "sample_ratio": sample_ratio,
            "corrupted_images": len(corrupted_images),
            "invalid_format": len(invalid_format_images),
            "size_statistics": {
                "average_width": avg_width,
                "average_height": avg_height,
                "min_size": min_size,
                "max_size": max_size,
            },
            "errors": errors,
            "warnings": warnings,
        }

    def _check_single_image(self, img_file: Path) -> Optional[Dict[str, Any]]:
        """检查单个图像(用于并行处理)"""
        try:
            img = cv2.imread(str(img_file))
            if img is None:
                return {
                    "error": f"无法读取图像: {img_file.name}",
                    "size": None,
                    "warning": None,
                }

            h, w = img.shape[:2]
            result = {"size": (w, h), "error": None, "warning": None}

            # 检查图像尺寸
            if w < 32 or h < 32:
                result["warning"] = f"{img_file.name} 图像尺寸过小: {w}x{h}"
            elif w > 10000 or h > 10000:
                result["warning"] = f"{img_file.name} 图像尺寸过大: {w}x{h}"

            # 检查图像是否损坏
            if img.size == 0:
                result["error"] = f"图像数据为空: {img_file.name}"

            return result

        except Exception as e:
            return {
                "error": f"读取图像失败 {img_file.name}: {e}",
                "size": None,
                "warning": None,
            }

    def _stratified_sample_images(
        self, image_files: List[Path], sample_ratio: float
    ) -> List[Path]:
        """分层采样图像(按文件大小分层)"""
        # 按文件大小分为3层: 小、中、大
        file_sizes = [(f, f.stat().st_size) for f in image_files]
        file_sizes.sort(key=lambda x: x[1])

        n = len(file_sizes)
        small = file_sizes[: n // 3]
        medium = file_sizes[n // 3 : 2 * n // 3]
        large = file_sizes[2 * n // 3 :]

        # 每层按比例采样
        sampled = []
        for layer in [small, medium, large]:
            if layer:
                sample_size = max(1, int(len(layer) * sample_ratio))
                sampled.extend(random.sample([f for f, _ in layer], sample_size))

        return sampled

    def _check_class_distribution(self) -> Dict[str, Any]:
        """检查类别分布"""
        warnings = []
        class_counts = Counter()
        total_annotations = 0

        label_files = list(self.labels_dir.glob("*.txt"))

        for label_file in label_files:
            try:
                with open(label_file, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) == 5:
                            class_id = int(parts[0])
                            class_counts[class_id] += 1
                            total_annotations += 1
            except Exception as _e:
                self.logger.debug(
                    "Class distribution read failed for %s: %s",
                    label_file,
                    _e,
                    exc_info=True,
                )
        # 检查类别不平衡
        if class_counts:
            max_count = max(class_counts.values())
            min_count = min(class_counts.values())
            imbalance_ratio = max_count / min_count if min_count > 0 else float("inf")

            if imbalance_ratio > 10:
                warnings.append(
                    f"类别分布严重不平衡（最大/最小比例: {imbalance_ratio:.1f}）"
                )

            # 检查是否有类别没有样本
            if self.classes:
                missing_classes = []
                for i, class_name in enumerate(self.classes):
                    if i not in class_counts:
                        missing_classes.append(class_name)

                if missing_classes:
                    warnings.append(f"以下类别没有样本: {', '.join(missing_classes)}")

        # 计算分布统计
        distribution = {}
        if self.classes:
            for i, class_name in enumerate(self.classes):
                count = class_counts.get(i, 0)
                percentage = (
                    (count / total_annotations * 100) if total_annotations > 0 else 0
                )
                distribution[class_name] = {"count": count, "percentage": percentage}
        else:
            for class_id, count in class_counts.items():
                percentage = (
                    (count / total_annotations * 100) if total_annotations > 0 else 0
                )
                distribution[f"class_{class_id}"] = {
                    "count": count,
                    "percentage": percentage,
                }

        return {
            "total_annotations": total_annotations,
            "total_classes": len(class_counts),
            "statistics": distribution,
            "warnings": warnings,
            "imbalance_ratio": imbalance_ratio if class_counts else 0,
        }

    def _check_anomalies(self) -> Dict[str, Any]:
        """检查异常样本"""
        warnings = []
        anomalies = {
            "empty_labels": [],
            "large_bboxes": [],
            "small_bboxes": [],
            "out_of_bounds": [],
        }

        label_files = list(self.labels_dir.glob("*.txt"))
        image_files = self._image_files_by_stem()

        for label_file in label_files:
            # 检查对应的图像
            img_file = image_files.get(label_file.stem)

            if not img_file:
                continue

            try:
                img = cv2.imread(str(img_file))
                if img is None:
                    continue

                img_height, img_width = img.shape[:2]

                with open(label_file, "r", encoding="utf-8") as f:
                    lines = [line.strip() for line in f if line.strip()]

                # 检查空标注
                if not lines:
                    anomalies["empty_labels"].append(str(label_file))
                    warnings.append(f"{label_file.name} 没有标注")
                    continue

                # 检查每个标注
                for line in lines:
                    parts = line.split()
                    if len(parts) != 5:
                        continue

                    try:
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])

                        # 检查超大边界框
                        if width > 0.9 or height > 0.9:
                            anomalies["large_bboxes"].append(
                                f"{label_file.name}: {width:.2f}x{height:.2f}"
                            )
                            warnings.append(
                                f"{label_file.name} 边界框过大: {width:.2f}x{height:.2f}"
                            )

                        # 检查过小边界框
                        if width < 0.01 or height < 0.01:
                            anomalies["small_bboxes"].append(
                                f"{label_file.name}: {width:.2f}x{height:.2f}"
                            )
                            warnings.append(
                                f"{label_file.name} 边界框过小: {width:.2f}x{height:.2f}"
                            )

                        # 检查边界框是否超出图像
                        x_min = (x_center - width / 2) * img_width
                        y_min = (y_center - height / 2) * img_height
                        x_max = (x_center + width / 2) * img_width
                        y_max = (y_center + height / 2) * img_height

                        if (
                            x_min < 0
                            or y_min < 0
                            or x_max > img_width
                            or y_max > img_height
                        ):
                            anomalies["out_of_bounds"].append(f"{label_file.name}")
                            warnings.append(f"{label_file.name} 边界框超出图像范围")

                    except ValueError:
                        pass

            except Exception as e:
                warnings.append(f"检查 {label_file.name} 时出错: {e}")

        return {
            "anomalies": anomalies,
            "total_anomalies": sum(len(v) for v in anomalies.values()),
            "warnings": warnings,
        }

    def _generate_recommendations(self, results: Dict[str, Any]) -> List[str]:
        """生成改进建议"""
        recommendations = []

        # 基于错误生成建议
        if results["errors"]:
            recommendations.append("发现标注错误，建议修复后再训练")

        # 基于类别分布生成建议
        if "distribution" in results["checks"]:
            dist_result = results["checks"]["distribution"]
            if dist_result.get("imbalance_ratio", 0) > 10:
                recommendations.append(
                    "类别分布不平衡，建议增加少数类别的样本或使用类别权重"
                )

        # 基于异常样本生成建议
        if "anomalies" in results["checks"]:
            anomaly_result = results["checks"]["anomalies"]
            if anomaly_result.get("total_anomalies", 0) > 0:
                recommendations.append("发现异常样本，建议检查并修正标注")

        # 基于图像质量生成建议
        if "images" in results["checks"]:
            image_result = results["checks"]["images"]
            if image_result.get("corrupted_images", 0) > 0:
                recommendations.append("发现损坏的图像，建议删除或替换")

        if not recommendations:
            recommendations.append("数据集质量良好，可以开始训练")

        return recommendations

    def generate_report(self, output_path: Optional[str] = None) -> str:
        """
        生成质量检查报告

        Args:
            output_path: 输出路径（None则返回字符串）

        Returns:
            报告内容
        """
        results = self.check_dataset_quality()

        report_lines = [
            "=" * 60,
            "数据集质量检查报告",
            "=" * 60,
            f"总体评分: {results['overall_score']:.1f}/100",
            "",
            "统计信息:",
            f"  图像数量: {results['statistics'].get('total_images', 0)}",
            f"  标签数量: {results['statistics'].get('total_labels', 0)}",
            f"  错误数量: {results['statistics'].get('total_errors', 0)}",
            f"  警告数量: {results['statistics'].get('total_warnings', 0)}",
            "",
        ]

        # 类别分布
        if "class_distribution" in results["statistics"]:
            report_lines.append("类别分布:")
            for class_name, stats in results["statistics"][
                "class_distribution"
            ].items():
                report_lines.append(
                    f"  {class_name}: {stats['count']} ({stats['percentage']:.1f}%)"
                )
            report_lines.append("")

        # 错误列表
        if results["errors"]:
            report_lines.append("错误列表:")
            for error in results["errors"][:20]:  # 只显示前20个
                report_lines.append(f"  - {error}")
            if len(results["errors"]) > 20:
                report_lines.append(f"  ... 还有 {len(results['errors']) - 20} 个错误")
            report_lines.append("")

        # 警告列表
        if results["warnings"]:
            report_lines.append("警告列表:")
            for warning in results["warnings"][:20]:  # 只显示前20个
                report_lines.append(f"  - {warning}")
            if len(results["warnings"]) > 20:
                report_lines.append(
                    f"  ... 还有 {len(results['warnings']) - 20} 个警告"
                )
            report_lines.append("")

        # 建议
        if results["recommendations"]:
            report_lines.append("改进建议:")
            for rec in results["recommendations"]:
                report_lines.append(f"  - {rec}")
            report_lines.append("")

        report_lines.append("=" * 60)

        report_content = "\n".join(report_lines)

        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(report_content)
            self.logger.info(f"报告已保存到: {output_path}")

        return report_content

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "total_checks": self._total_checks,
            "total_errors_found": self._total_errors_found,
            "total_warnings_found": self._total_warnings_found,
        }


def check_dataset_quality(
    images_dir: str,
    labels_dir: str,
    classes_file: Optional[str] = None,
    logger: Optional[logging.Logger] = None,
    **kwargs,
) -> Dict[str, Any]:
    """
    便捷函数：检查数据集质量

    Args:
        images_dir: 图像目录
        labels_dir: 标签目录
        classes_file: 类别文件路径
        logger: 日志记录器
        **kwargs: 其他参数

    Returns:
        质量检查结果字典
    """
    checker = DatasetQualityChecker(images_dir, labels_dir, classes_file, logger)
    return checker.check_dataset_quality(**kwargs)
