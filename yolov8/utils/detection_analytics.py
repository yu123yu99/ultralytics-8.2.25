#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检测分析模块
提供检测结果统计分析、趋势分析、异常检测等功能
"""

import logging
import os
import json
from typing import Optional, Dict, Any, List, Tuple
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict, Counter
from dataclasses import dataclass, field

from yolov8.utils.common.standardized_logger import get_logger


@dataclass
class DetectionStats:
    """检测统计信息"""

    total_detections: int
    unique_classes: List[str]
    class_counts: Dict[str, int]
    confidence_distribution: Dict[str, int]
    time_range: Tuple[datetime, datetime]
    average_confidence: float
    detection_rate: float  # 检测率（检测数/时间）


@dataclass
class DetectionTrend:
    """检测趋势"""

    time_period: str
    total_detections: int
    class_trends: Dict[str, List[int]]
    confidence_trend: List[float]
    anomaly_points: List[datetime]


class DetectionAnalytics:
    """
    检测分析器
    分析检测结果并提供洞察
    """

    def __init__(self, detection_history_file: Optional[str] = None, logger=None):
        """
        初始化检测分析器

        Args:
            detection_history_file: 检测历史文件路径（可选）
            logger: 日志记录器（可选，默认使用 StandardizedLogger）
        """
        self.logger = logger or get_logger(__name__)

        if detection_history_file and Path(detection_history_file).exists():
            self.history_file = Path(detection_history_file)
        else:
            # 使用默认路径
            from yolov8.utils.config import ConfigManager

            config = ConfigManager()
            default_path = config.get("detection.history.file", default="data/detections/detection_history.json")
            self.history_file = Path(default_path)

        # 检测数据
        self.detections: List[Dict[str, Any]] = []

        # 统计信息
        self._total_analyses = 0

        # 加载历史数据
        self._load_history()

    def _load_history(self):
        """加载检测历史"""
        if self.history_file.exists():
            try:
                with open(self.history_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.detections = data.get("detections", [])
                self.logger.info(f"已加载 {len(self.detections)} 条检测记录")
            except Exception as e:
                self.logger.warning(f"加载检测历史失败: {e}")

    def add_detection(
        self,
        detections: List[Dict[str, Any]],
        timestamp: Optional[datetime] = None,
        source: Optional[str] = None,
        model_path: Optional[str] = None,
    ):
        """
        添加检测记录

        Args:
            detections: 检测结果列表
            timestamp: 时间戳（None则使用当前时间）
            source: 数据源
            model_path: 模型路径
        """
        if timestamp is None:
            timestamp = datetime.now()

        record = {
            "timestamp": timestamp.isoformat(),
            "source": source,
            "model_path": model_path,
            "detections": detections,
            "count": len(detections),
        }

        self.detections.append(record)

        # 保存到文件（可选，可以批量保存）
        self._save_history()

    def _save_history(self):
        """保存检测历史"""
        try:
            self.history_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.history_file, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "detections": self.detections[-10000:],  # 只保留最近10000条
                        "last_updated": datetime.now().isoformat(),
                    },
                    f,
                    indent=2,
                    ensure_ascii=False,
                )
        except Exception as e:
            self.logger.warning(f"保存检测历史失败: {e}")

    def analyze_statistics(
        self, start_time: Optional[datetime] = None, end_time: Optional[datetime] = None
    ) -> DetectionStats:
        """
        分析检测统计

        Args:
            start_time: 开始时间（None则从最早开始）
            end_time: 结束时间（None则到最新）

        Returns:
            检测统计信息
        """
        self._total_analyses += 1

        # 过滤时间范围
        filtered_detections = self.detections
        if start_time or end_time:
            filtered_detections = []
            for record in self.detections:
                record_time = datetime.fromisoformat(record["timestamp"])
                if start_time and record_time < start_time:
                    continue
                if end_time and record_time > end_time:
                    continue
                filtered_detections.append(record)

        # 统计
        total_detections = 0
        class_counts = Counter()
        confidence_values = []
        timestamps = []

        for record in filtered_detections:
            total_detections += record["count"]
            timestamps.append(datetime.fromisoformat(record["timestamp"]))

            for det in record.get("detections", []):
                class_name = det.get("class", "unknown")
                confidence = det.get("confidence", 0.0)

                class_counts[class_name] += 1
                confidence_values.append(confidence)

        # 计算时间范围
        if timestamps:
            time_range = (min(timestamps), max(timestamps))
            time_span = (time_range[1] - time_range[0]).total_seconds()
            detection_rate = total_detections / max(time_span, 1)  # 每秒检测数
        else:
            time_range = (datetime.now(), datetime.now())
            detection_rate = 0.0

        # 置信度分布
        confidence_distribution = {
            "high": len([c for c in confidence_values if c >= 0.7]),
            "medium": len([c for c in confidence_values if 0.5 <= c < 0.7]),
            "low": len([c for c in confidence_values if c < 0.5]),
        }

        stats = DetectionStats(
            total_detections=total_detections,
            unique_classes=list(class_counts.keys()),
            class_counts=dict(class_counts),
            confidence_distribution=confidence_distribution,
            time_range=time_range,
            average_confidence=sum(confidence_values) / len(confidence_values) if confidence_values else 0.0,
            detection_rate=detection_rate,
        )

        return stats

    def analyze_trends(
        self,
        period: str = "hour",  # hour, day, week
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> DetectionTrend:
        """
        分析检测趋势

        Args:
            period: 时间周期
            start_time: 开始时间
            end_time: 结束时间

        Returns:
            检测趋势信息
        """
        # 过滤数据
        filtered_detections = self.detections
        if start_time or end_time:
            filtered_detections = [
                r
                for r in self.detections
                if (not start_time or datetime.fromisoformat(r["timestamp"]) >= start_time)
                and (not end_time or datetime.fromisoformat(r["timestamp"]) <= end_time)
            ]

        # 按时间周期分组
        period_groups = defaultdict(list)

        for record in filtered_detections:
            timestamp = datetime.fromisoformat(record["timestamp"])

            if period == "hour":
                period_key = timestamp.strftime("%Y-%m-%d %H:00")
            elif period == "day":
                period_key = timestamp.strftime("%Y-%m-%d")
            elif period == "week":
                period_key = timestamp.strftime("%Y-W%W")
            else:
                period_key = timestamp.strftime("%Y-%m-%d")

            period_groups[period_key].append(record)

        # 计算趋势
        class_trends = defaultdict(list)
        confidence_trend = []
        total_detections = 0

        for period_key in sorted(period_groups.keys()):
            period_records = period_groups[period_key]
            period_total = sum(r["count"] for r in period_records)
            total_detections += period_total

            # 类别趋势
            # ✅ 性能优化：使用列表推导式扁平化处理，减少嵌套循环
            period_class_counts = Counter()
            period_confidences = []

            # 扁平化处理，减少嵌套循环
            all_detections = [det for record in period_records for det in record.get("detections", [])]

            # 批量处理检测结果
            for det in all_detections:
                class_name = det.get("class", "unknown")
                confidence = det.get("confidence", 0.0)
                period_class_counts[class_name] += 1
                period_confidences.append(confidence)

            # ✅ 性能优化：使用集合操作优化循环
            all_class_names = set(class_trends.keys()) | set(period_class_counts.keys())
            for class_name in all_class_names:
                if class_name not in class_trends:
                    class_trends[class_name] = []
                class_trends[class_name].append(period_class_counts.get(class_name, 0))

            # 置信度趋势
            avg_confidence = sum(period_confidences) / len(period_confidences) if period_confidences else 0.0
            confidence_trend.append(avg_confidence)

        # 检测异常点（简化方法：检测突然变化）
        anomaly_points = self._detect_anomalies(period_groups)

        trend = DetectionTrend(
            time_period=period,
            total_detections=total_detections,
            class_trends=dict(class_trends),
            confidence_trend=confidence_trend,
            anomaly_points=anomaly_points,
        )

        return trend

    def _detect_anomalies(self, period_groups: Dict[str, List[Dict[str, Any]]]) -> List[datetime]:
        """
        检测异常点

        Args:
            period_groups: 按周期分组的数据

        Returns:
            异常时间点列表
        """
        anomalies = []

        if len(period_groups) < 3:
            return anomalies

        # 计算每个周期的检测数
        period_counts = {period: sum(r["count"] for r in records) for period, records in period_groups.items()}

        counts = list(period_counts.values())

        # 计算均值和标准差
        mean_count = sum(counts) / len(counts)
        variance = sum((c - mean_count) ** 2 for c in counts) / len(counts)
        std_dev = variance**0.5

        # 检测异常（超过2个标准差）
        threshold = mean_count + 2 * std_dev

        for period, count in period_counts.items():
            if count > threshold:
                # 解析时间
                try:
                    if ":" in period:
                        timestamp = datetime.strptime(period, "%Y-%m-%d %H:00")
                    else:
                        timestamp = datetime.strptime(period, "%Y-%m-%d")
                    anomalies.append(timestamp)
                except Exception as e:
                    # 时间戳解析失败，跳过该异常（不影响主流程）
                    self.logger.debug(f"时间戳解析失败: {e}")

        return anomalies

    def generate_report(self, output_path: Optional[str] = None) -> str:
        """
        生成分析报告

        Args:
            output_path: 输出路径（None则自动生成）

        Returns:
            报告文件路径
        """
        if output_path is None:
            output_path = f"runs/detection_analytics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        stats = self.analyze_statistics()
        trend = self.analyze_trends()

        report = {
            "generated_at": datetime.now().isoformat(),
            "statistics": {
                "total_detections": stats.total_detections,
                "unique_classes": stats.unique_classes,
                "class_counts": stats.class_counts,
                "confidence_distribution": stats.confidence_distribution,
                "average_confidence": stats.average_confidence,
                "detection_rate": stats.detection_rate,
                "time_range": [stats.time_range[0].isoformat(), stats.time_range[1].isoformat()],
            },
            "trends": {
                "time_period": trend.time_period,
                "total_detections": trend.total_detections,
                "class_trends": trend.class_trends,
                "confidence_trend": trend.confidence_trend,
                "anomaly_points": [t.isoformat() for t in trend.anomaly_points],
            },
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        self.logger.info(f"检测分析报告已生成: {output_path}")

        return output_path

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息

        Returns:
            统计字典
        """
        return {"total_detections": len(self.detections), "total_analyses": self._total_analyses}


def create_detection_analytics(
    detection_history_file: Optional[str] = None, logger: Optional[logging.Logger] = None
) -> DetectionAnalytics:
    """
    创建检测分析器实例

    Args:
        detection_history_file: 检测历史文件路径
        logger: 日志记录器

    Returns:
        DetectionAnalytics实例
    """
    return DetectionAnalytics(detection_history_file, logger)


import logging
import os
import json
from typing import Optional, Dict, Any, List, Tuple
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict, Counter
from dataclasses import dataclass, field

from yolov8.utils.common.standardized_logger import get_logger


@dataclass
class DetectionStats:
    """检测统计信息"""

    total_detections: int
    unique_classes: List[str]
    class_counts: Dict[str, int]
    confidence_distribution: Dict[str, int]
    time_range: Tuple[datetime, datetime]
    average_confidence: float
    detection_rate: float  # 检测率（检测数/时间）


@dataclass
class DetectionTrend:
    """检测趋势"""

    time_period: str
    total_detections: int
    class_trends: Dict[str, List[int]]
    confidence_trend: List[float]
    anomaly_points: List[datetime]


class DetectionAnalytics:
    """
    检测分析器
    分析检测结果并提供洞察
    """

    def __init__(self, detection_history_file: Optional[str] = None, logger=None):
        """
        初始化检测分析器

        Args:
            detection_history_file: 检测历史文件路径（可选）
            logger: 日志记录器（可选，默认使用 StandardizedLogger）
        """
        self.logger = logger or get_logger(__name__)

        if detection_history_file and Path(detection_history_file).exists():
            self.history_file = Path(detection_history_file)
        else:
            # 使用默认路径
            from yolov8.utils.config import ConfigManager

            config = ConfigManager()
            default_path = config.get("detection.history.file", default="data/detections/detection_history.json")
            self.history_file = Path(default_path)

        # 检测数据
        self.detections: List[Dict[str, Any]] = []

        # 统计信息
        self._total_analyses = 0

        # 加载历史数据
        self._load_history()

    def _load_history(self):
        """加载检测历史"""
        if self.history_file.exists():
            try:
                with open(self.history_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.detections = data.get("detections", [])
                self.logger.info(f"已加载 {len(self.detections)} 条检测记录")
            except Exception as e:
                self.logger.warning(f"加载检测历史失败: {e}")

    def add_detection(
        self,
        detections: List[Dict[str, Any]],
        timestamp: Optional[datetime] = None,
        source: Optional[str] = None,
        model_path: Optional[str] = None,
    ):
        """
        添加检测记录

        Args:
            detections: 检测结果列表
            timestamp: 时间戳（None则使用当前时间）
            source: 数据源
            model_path: 模型路径
        """
        if timestamp is None:
            timestamp = datetime.now()

        record = {
            "timestamp": timestamp.isoformat(),
            "source": source,
            "model_path": model_path,
            "detections": detections,
            "count": len(detections),
        }

        self.detections.append(record)

        # 保存到文件（可选，可以批量保存）
        self._save_history()

    def _save_history(self):
        """保存检测历史"""
        try:
            self.history_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.history_file, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "detections": self.detections[-10000:],  # 只保留最近10000条
                        "last_updated": datetime.now().isoformat(),
                    },
                    f,
                    indent=2,
                    ensure_ascii=False,
                )
        except Exception as e:
            self.logger.warning(f"保存检测历史失败: {e}")

    def analyze_statistics(
        self, start_time: Optional[datetime] = None, end_time: Optional[datetime] = None
    ) -> DetectionStats:
        """
        分析检测统计

        Args:
            start_time: 开始时间（None则从最早开始）
            end_time: 结束时间（None则到最新）

        Returns:
            检测统计信息
        """
        self._total_analyses += 1

        # 过滤时间范围
        filtered_detections = self.detections
        if start_time or end_time:
            filtered_detections = []
            for record in self.detections:
                record_time = datetime.fromisoformat(record["timestamp"])
                if start_time and record_time < start_time:
                    continue
                if end_time and record_time > end_time:
                    continue
                filtered_detections.append(record)

        # 统计
        total_detections = 0
        class_counts = Counter()
        confidence_values = []
        timestamps = []

        for record in filtered_detections:
            total_detections += record["count"]
            timestamps.append(datetime.fromisoformat(record["timestamp"]))

            for det in record.get("detections", []):
                class_name = det.get("class", "unknown")
                confidence = det.get("confidence", 0.0)

                class_counts[class_name] += 1
                confidence_values.append(confidence)

        # 计算时间范围
        if timestamps:
            time_range = (min(timestamps), max(timestamps))
            time_span = (time_range[1] - time_range[0]).total_seconds()
            detection_rate = total_detections / max(time_span, 1)  # 每秒检测数
        else:
            time_range = (datetime.now(), datetime.now())
            detection_rate = 0.0

        # 置信度分布
        confidence_distribution = {
            "high": len([c for c in confidence_values if c >= 0.7]),
            "medium": len([c for c in confidence_values if 0.5 <= c < 0.7]),
            "low": len([c for c in confidence_values if c < 0.5]),
        }

        stats = DetectionStats(
            total_detections=total_detections,
            unique_classes=list(class_counts.keys()),
            class_counts=dict(class_counts),
            confidence_distribution=confidence_distribution,
            time_range=time_range,
            average_confidence=sum(confidence_values) / len(confidence_values) if confidence_values else 0.0,
            detection_rate=detection_rate,
        )

        return stats

    def analyze_trends(
        self,
        period: str = "hour",  # hour, day, week
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> DetectionTrend:
        """
        分析检测趋势

        Args:
            period: 时间周期
            start_time: 开始时间
            end_time: 结束时间

        Returns:
            检测趋势信息
        """
        # 过滤数据
        filtered_detections = self.detections
        if start_time or end_time:
            filtered_detections = [
                r
                for r in self.detections
                if (not start_time or datetime.fromisoformat(r["timestamp"]) >= start_time)
                and (not end_time or datetime.fromisoformat(r["timestamp"]) <= end_time)
            ]

        # 按时间周期分组
        period_groups = defaultdict(list)

        for record in filtered_detections:
            timestamp = datetime.fromisoformat(record["timestamp"])

            if period == "hour":
                period_key = timestamp.strftime("%Y-%m-%d %H:00")
            elif period == "day":
                period_key = timestamp.strftime("%Y-%m-%d")
            elif period == "week":
                period_key = timestamp.strftime("%Y-W%W")
            else:
                period_key = timestamp.strftime("%Y-%m-%d")

            period_groups[period_key].append(record)

        # 计算趋势
        class_trends = defaultdict(list)
        confidence_trend = []
        total_detections = 0

        for period_key in sorted(period_groups.keys()):
            period_records = period_groups[period_key]
            period_total = sum(r["count"] for r in period_records)
            total_detections += period_total

            # 类别趋势
            # ✅ 性能优化：使用列表推导式扁平化处理，减少嵌套循环
            period_class_counts = Counter()
            period_confidences = []

            # 扁平化处理，减少嵌套循环
            all_detections = [det for record in period_records for det in record.get("detections", [])]

            # 批量处理检测结果
            for det in all_detections:
                class_name = det.get("class", "unknown")
                confidence = det.get("confidence", 0.0)
                period_class_counts[class_name] += 1
                period_confidences.append(confidence)

            # ✅ 性能优化：使用集合操作优化循环
            all_class_names = set(class_trends.keys()) | set(period_class_counts.keys())
            for class_name in all_class_names:
                if class_name not in class_trends:
                    class_trends[class_name] = []
                class_trends[class_name].append(period_class_counts.get(class_name, 0))

            # 置信度趋势
            avg_confidence = sum(period_confidences) / len(period_confidences) if period_confidences else 0.0
            confidence_trend.append(avg_confidence)

        # 检测异常点（简化方法：检测突然变化）
        anomaly_points = self._detect_anomalies(period_groups)

        trend = DetectionTrend(
            time_period=period,
            total_detections=total_detections,
            class_trends=dict(class_trends),
            confidence_trend=confidence_trend,
            anomaly_points=anomaly_points,
        )

        return trend

    def _detect_anomalies(self, period_groups: Dict[str, List[Dict[str, Any]]]) -> List[datetime]:
        """
        检测异常点

        Args:
            period_groups: 按周期分组的数据

        Returns:
            异常时间点列表
        """
        anomalies = []

        if len(period_groups) < 3:
            return anomalies

        # 计算每个周期的检测数
        period_counts = {period: sum(r["count"] for r in records) for period, records in period_groups.items()}

        counts = list(period_counts.values())

        # 计算均值和标准差
        mean_count = sum(counts) / len(counts)
        variance = sum((c - mean_count) ** 2 for c in counts) / len(counts)
        std_dev = variance**0.5

        # 检测异常（超过2个标准差）
        threshold = mean_count + 2 * std_dev

        for period, count in period_counts.items():
            if count > threshold:
                # 解析时间
                try:
                    if ":" in period:
                        timestamp = datetime.strptime(period, "%Y-%m-%d %H:00")
                    else:
                        timestamp = datetime.strptime(period, "%Y-%m-%d")
                    anomalies.append(timestamp)
                except Exception as e:
                    # 时间戳解析失败，跳过该异常（不影响主流程）
                    self.logger.debug(f"时间戳解析失败: {e}")

        return anomalies

    def generate_report(self, output_path: Optional[str] = None) -> str:
        """
        生成分析报告

        Args:
            output_path: 输出路径（None则自动生成）

        Returns:
            报告文件路径
        """
        if output_path is None:
            output_path = f"runs/detection_analytics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        stats = self.analyze_statistics()
        trend = self.analyze_trends()

        report = {
            "generated_at": datetime.now().isoformat(),
            "statistics": {
                "total_detections": stats.total_detections,
                "unique_classes": stats.unique_classes,
                "class_counts": stats.class_counts,
                "confidence_distribution": stats.confidence_distribution,
                "average_confidence": stats.average_confidence,
                "detection_rate": stats.detection_rate,
                "time_range": [stats.time_range[0].isoformat(), stats.time_range[1].isoformat()],
            },
            "trends": {
                "time_period": trend.time_period,
                "total_detections": trend.total_detections,
                "class_trends": trend.class_trends,
                "confidence_trend": trend.confidence_trend,
                "anomaly_points": [t.isoformat() for t in trend.anomaly_points],
            },
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        self.logger.info(f"检测分析报告已生成: {output_path}")

        return output_path

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息

        Returns:
            统计字典
        """
        return {"total_detections": len(self.detections), "total_analyses": self._total_analyses}


def create_detection_analytics(
    detection_history_file: Optional[str] = None, logger: Optional[logging.Logger] = None
) -> DetectionAnalytics:
    """
    创建检测分析器实例

    Args:
        detection_history_file: 检测历史文件路径
        logger: 日志记录器

    Returns:
        DetectionAnalytics实例
    """
    return DetectionAnalytics(detection_history_file, logger)
