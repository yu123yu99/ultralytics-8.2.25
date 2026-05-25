#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能检测结果分析模块
提供检测结果的深度分析、趋势分析、异常检测和智能报告生成
"""

import json
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from datetime import datetime, timedelta
from collections import Counter, defaultdict
import logging

try:
    from utils.common_init import init_common_modules

    config, logger, path_helper = init_common_modules()
except Exception:
    logger = logging.getLogger(__name__)
    config = None


class IntelligentDetectionAnalyzer:
    """智能检测结果分析器"""

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        初始化智能分析器

        Args:
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)

    def analyze_detection_results(
        self, results: List[Dict[str, Any]], time_window: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        分析检测结果

        Args:
            results: 检测结果列表
            time_window: 时间窗口（秒）

        Returns:
            分析结果字典
        """
        if not results:
            return {"error": "无检测结果"}

        analysis = {
            "summary": self._generate_summary(results),
            "class_analysis": self._analyze_classes(results),
            "confidence_analysis": self._analyze_confidence(results),
            "spatial_analysis": self._analyze_spatial_distribution(results),
            "temporal_analysis": self._analyze_temporal_patterns(results, time_window),
            "anomaly_detection": self._detect_anomalies(results),
            "recommendations": [],
        }

        # 生成建议
        analysis["recommendations"] = self._generate_recommendations(analysis)

        return analysis

    def _generate_summary(self, results: List[Dict]) -> Dict:
        """生成摘要"""
        total_detections = len(results)
        unique_classes = set()
        confidences = []

        for result in results:
            if "class" in result:
                unique_classes.add(result["class"])
            if "confidence" in result:
                confidences.append(result["confidence"])

        return {
            "total_detections": total_detections,
            "unique_classes": len(unique_classes),
            "class_list": list(unique_classes),
            "avg_confidence": np.mean(confidences) if confidences else 0.0,
            "min_confidence": np.min(confidences) if confidences else 0.0,
            "max_confidence": np.max(confidences) if confidences else 0.0,
        }

    def _analyze_classes(self, results: List[Dict]) -> Dict:
        """分析类别分布"""
        class_counts = Counter()
        class_confidences = defaultdict(list)

        for result in results:
            if "class" in result:
                class_name = result["class"]
                class_counts[class_name] += 1
                if "confidence" in result:
                    class_confidences[class_name].append(result["confidence"])

        class_stats = {}
        for class_name, count in class_counts.items():
            confidences = class_confidences[class_name]
            class_stats[class_name] = {
                "count": count,
                "percentage": count / len(results) * 100 if results else 0,
                "avg_confidence": np.mean(confidences) if confidences else 0.0,
                "min_confidence": np.min(confidences) if confidences else 0.0,
                "max_confidence": np.max(confidences) if confidences else 0.0,
            }

        return {
            "distribution": dict(class_counts),
            "statistics": class_stats,
            "imbalance_ratio": self._calculate_imbalance_ratio(class_counts),
        }

    def _analyze_confidence(self, results: List[Dict]) -> Dict:
        """分析置信度分布"""
        confidences = [r.get("confidence", 0) for r in results if "confidence" in r]

        if not confidences:
            return {}

        # 置信度区间统计
        bins = [0.0, 0.3, 0.5, 0.7, 0.9, 1.0]
        hist, _ = np.histogram(confidences, bins=bins)

        return {
            "mean": np.mean(confidences),
            "median": np.median(confidences),
            "std": np.std(confidences),
            "min": np.min(confidences),
            "max": np.max(confidences),
            "distribution": {
                "low (0-0.3)": int(hist[0]),
                "medium (0.3-0.5)": int(hist[1]),
                "high (0.5-0.7)": int(hist[2]),
                "very_high (0.7-0.9)": int(hist[3]),
                "excellent (0.9-1.0)": int(hist[4]),
            },
            "low_confidence_count": sum(1 for c in confidences if c < 0.5),
        }

    def _analyze_spatial_distribution(self, results: List[Dict]) -> Dict:
        """分析空间分布"""
        if not results or "bbox" not in results[0]:
            return {}

        # 分析边界框位置和大小
        bbox_centers = []
        bbox_sizes = []

        for result in results:
            if "bbox" in result:
                bbox = result["bbox"]
                if len(bbox) == 4:
                    x1, y1, x2, y2 = bbox
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    width = x2 - x1
                    height = y2 - y1
                    area = width * height

                    bbox_centers.append((center_x, center_y))
                    bbox_sizes.append(area)

        if not bbox_centers:
            return {}

        centers = np.array(bbox_centers)
        sizes = np.array(bbox_sizes)

        return {
            "center_distribution": {
                "mean_x": float(np.mean(centers[:, 0])),
                "mean_y": float(np.mean(centers[:, 1])),
                "std_x": float(np.std(centers[:, 0])),
                "std_y": float(np.std(centers[:, 1])),
            },
            "size_distribution": {
                "mean": float(np.mean(sizes)),
                "median": float(np.median(sizes)),
                "std": float(np.std(sizes)),
                "min": float(np.min(sizes)),
                "max": float(np.max(sizes)),
            },
            "density_analysis": {
                "clustered": len(bbox_centers) > 10 and np.std(centers[:, 0]) < np.mean(centers[:, 0]) * 0.3
            },
        }

    def _analyze_temporal_patterns(self, results: List[Dict], time_window: Optional[float]) -> Dict:
        """分析时间模式"""
        if not time_window or "timestamp" not in results[0]:
            return {}

        timestamps = [r.get("timestamp", 0) for r in results]
        if not timestamps:
            return {}

        # 计算检测率
        time_span = max(timestamps) - min(timestamps) if len(timestamps) > 1 else 1
        detection_rate = len(results) / time_span if time_span > 0 else 0

        # 时间分布
        time_bins = np.linspace(min(timestamps), max(timestamps), 10)
        hist, _ = np.histogram(timestamps, bins=time_bins)

        return {
            "detection_rate": detection_rate,
            "time_span": time_span,
            "distribution": {"peaks": int(np.max(hist)), "valleys": int(np.min(hist)), "variance": float(np.var(hist))},
            "trend": "increasing" if len(results) > 10 and timestamps[-1] > timestamps[0] else "stable",
        }

    def _detect_anomalies(self, results: List[Dict]) -> Dict:
        """检测异常"""
        anomalies = {"low_confidence_detections": [], "unusual_classes": [], "outlier_bboxes": []}

        confidences = [r.get("confidence", 0) for r in results if "confidence" in r]
        if confidences:
            mean_conf = np.mean(confidences)
            std_conf = np.std(confidences)

            for i, result in enumerate(results):
                if "confidence" in result:
                    conf = result["confidence"]
                    if conf < mean_conf - 2 * std_conf:
                        anomalies["low_confidence_detections"].append(
                            {"index": i, "confidence": conf, "class": result.get("class", "Unknown")}
                        )

        # 检测异常边界框
        bbox_areas = []
        for result in results:
            if "bbox" in result:
                bbox = result["bbox"]
                if len(bbox) == 4:
                    x1, y1, x2, y2 = bbox
                    area = (x2 - x1) * (y2 - y1)
                    bbox_areas.append(area)

        if bbox_areas:
            mean_area = np.mean(bbox_areas)
            std_area = np.std(bbox_areas)

            for i, result in enumerate(results):
                if "bbox" in result:
                    bbox = result["bbox"]
                    if len(bbox) == 4:
                        x1, y1, x2, y2 = bbox
                        area = (x2 - x1) * (y2 - y1)
                        if area > mean_area + 3 * std_area or area < mean_area - 3 * std_area:
                            anomalies["outlier_bboxes"].append(
                                {"index": i, "area": area, "class": result.get("class", "Unknown")}
                            )

        # ✅ 增强：检测突发流量告警 (Bursty Detection)
        if len(results) > 20:
             # 如果某种类别占总比超过 80%，且平均置信度反而下降，可能为误检风暴
             stats = self._analyze_classes(results)["statistics"]
             for cls, stat in stats.items():
                 if stat["percentage"] > 80.0 and stat["avg_confidence"] < 0.4:
                     anomalies["burst_warning"] = f"Detected potential false alarm storm for class: {cls}"

        return anomalies

    def _calculate_imbalance_ratio(self, class_counts: Counter) -> float:
        """计算类别不平衡比例"""
        if not class_counts:
            return 0.0

        counts = list(class_counts.values())
        if len(counts) < 2:
            return 0.0

        max_count = max(counts)
        min_count = min(counts)

        return (max_count - min_count) / max_count if max_count > 0 else 0.0

    def _generate_recommendations(self, analysis: Dict) -> List[str]:
        """生成建议"""
        recommendations = []

        # 基于类别不平衡
        imbalance = analysis.get("class_analysis", {}).get("imbalance_ratio", 0)
        if imbalance > 0.5:
            recommendations.append(f"检测到类别不平衡（比例: {imbalance:.2%}），建议使用数据增强或重新采样")

        # 基于低置信度检测
        low_conf_count = analysis.get("confidence_analysis", {}).get("low_confidence_count", 0)
        total = analysis.get("summary", {}).get("total_detections", 0)
        if total > 0 and low_conf_count / total > 0.3:
            recommendations.append(
                f"发现 {low_conf_count} 个低置信度检测（{low_conf_count/total:.1%}），建议调整置信度阈值或改进模型"
            )

        # 基于异常检测
        anomalies = analysis.get("anomaly_detection", {})
        if anomalies.get("low_confidence_detections"):
            recommendations.append(
                f"发现 {len(anomalies['low_confidence_detections'])} 个异常低置信度检测，建议检查模型性能"
            )

        if anomalies.get("outlier_bboxes"):
            recommendations.append(f"发现 {len(anomalies['outlier_bboxes'])} 个异常边界框，建议检查标注质量")

        # 基于空间分布
        spatial = analysis.get("spatial_analysis", {})
        if spatial.get("density_analysis", {}).get("clustered"):
            recommendations.append("检测到目标聚集分布，可能需要调整检测策略")

        if not recommendations:
            recommendations.append("检测结果正常，未发现明显问题")

        return recommendations

    def generate_report(self, analysis: Dict, output_path: str, format: str = "text") -> bool:
        """
        生成分析报告

        Args:
            analysis: 分析结果
            output_path: 输出路径
            format: 报告格式 ('text', 'json', 'html')

        Returns:
            是否成功
        """
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        try:
            if format == "json":
                with open(output_file, "w", encoding="utf-8") as f:
                    json.dump(analysis, f, indent=2, ensure_ascii=False)

            elif format == "text":
                report = self._generate_text_report(analysis)
                with open(output_file, "w", encoding="utf-8") as f:
                    f.write(report)

            elif format == "html":
                report = self._generate_html_report(analysis)
                with open(output_file, "w", encoding="utf-8") as f:
                    f.write(report)

            self.logger.info(f"分析报告已生成: {output_path}")
            return True

        except Exception as e:
            self.logger.error(f"生成报告失败: {e}")
            return False

    def _generate_text_report(self, analysis: Dict) -> str:
        """生成文本报告"""
        report = []
        report.append("=" * 60)
        report.append("检测结果智能分析报告")
        report.append("=" * 60)
        report.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")

        # 摘要
        summary = analysis.get("summary", {})
        report.append("【摘要】")
        report.append(f"  总检测数: {summary.get('total_detections', 0)}")
        report.append(f"  类别数: {summary.get('unique_classes', 0)}")
        report.append(f"  平均置信度: {summary.get('avg_confidence', 0):.4f}")
        report.append("")

        # 类别分析
        class_analysis = analysis.get("class_analysis", {})
        if class_analysis:
            report.append("【类别分析】")
            stats = class_analysis.get("statistics", {})
            for class_name, stat in stats.items():
                report.append(f"  {class_name}:")
                report.append(f"    数量: {stat['count']} ({stat['percentage']:.1f}%)")
                report.append(f"    平均置信度: {stat['avg_confidence']:.4f}")
            report.append("")

        # 建议
        recommendations = analysis.get("recommendations", [])
        if recommendations:
            report.append("【建议】")
            for i, rec in enumerate(recommendations, 1):
                report.append(f"  {i}. {rec}")
            report.append("")

        return "\n".join(report)

    def _generate_html_report(self, analysis: Dict) -> str:
        """生成HTML报告"""
        html = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>检测结果分析报告</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        h1 {{ color: #4a90e2; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #4a90e2; color: white; }}
        .recommendation {{ background-color: #f0f0f0; padding: 10px; margin: 10px 0; border-left: 4px solid #4a90e2; }}
    </style>
</head>
<body>
    <h1>检测结果智能分析报告</h1>
    <p>生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    
    <h2>摘要</h2>
    <table>
        <tr><th>指标</th><th>值</th></tr>
        <tr><td>总检测数</td><td>{analysis.get('summary', {}).get('total_detections', 0)}</td></tr>
        <tr><td>类别数</td><td>{analysis.get('summary', {}).get('unique_classes', 0)}</td></tr>
        <tr><td>平均置信度</td><td>{analysis.get('summary', {}).get('avg_confidence', 0):.4f}</td></tr>
    </table>
    
    <h2>建议</h2>
"""
        for rec in analysis.get("recommendations", []):
            html += f'    <div class="recommendation">{rec}</div>\n'

        html += """
</body>
</html>
"""
        return html


def create_intelligent_detection_analyzer(logger: Optional[logging.Logger] = None) -> IntelligentDetectionAnalyzer:
    """创建智能检测分析器"""
    return IntelligentDetectionAnalyzer(logger)
