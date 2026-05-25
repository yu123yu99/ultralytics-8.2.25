#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检测历史记录模块
保存和回放检测结果
"""

import json
from typing import Dict, List, Optional, Any
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np
import threading

from yolov8.utils.common.standardized_logger import get_logger

# ✅ 统一错误处理导入
try:
    from yolov8.utils.common.error_management import handle_file_errors

    ERROR_HANDLER_AVAILABLE = True
except ImportError:
    ERROR_HANDLER_AVAILABLE = False

    def handle_file_errors(func):
        return func


class DetectionHistory:
    """检测历史记录器（单例模式）"""

    # 单例相关
    _instance = None
    _lock = threading.Lock()
    _initialized = False

    def __new__(
        cls, history_file: str = "runs/detection_history.json", max_records: int = 1000, auto_load: bool = True
    ):
        """
        单例模式实现

        Args:
            history_file: 历史记录文件路径
            max_records: 最大记录数
            auto_load: 是否自动加载历史记录（默认True，设为False可避免重复加载）
        """
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(DetectionHistory, cls).__new__(cls)
        return cls._instance

    def __init__(
        self, history_file: str = "runs/detection_history.json", max_records: int = 1000, auto_load: bool = True
    ):
        """
        初始化检测历史记录器（单例模式，只初始化一次）

        Args:
            history_file: 历史记录文件路径
            max_records: 最大记录数
            auto_load: 是否自动加载历史记录（默认True，设为False可避免重复加载）
        """
        # 单例模式：只初始化一次
        if DetectionHistory._initialized:
            return

        with DetectionHistory._lock:
            if DetectionHistory._initialized:
                return

            self.history_file = Path(history_file)
            self.max_records = max_records
            self.history: List[Dict[str, Any]] = []
            self.logger = get_logger(__name__)
            self._load_count = 0  # 记录加载次数，用于日志优化

            # 加载已有历史（如果启用自动加载）
            if auto_load:
                self.load_history()

            DetectionHistory._initialized = True

    @classmethod
    def get_instance(
        cls, history_file: str = "runs/detection_history.json", max_records: int = 1000, auto_load: bool = True
    ):
        """
        获取单例实例（推荐使用此方法）

        Args:
            history_file: 历史记录文件路径
            max_records: 最大记录数
            auto_load: 是否自动加载历史记录

        Returns:
            DetectionHistory 实例
        """
        return cls(history_file, max_records, auto_load)

    @classmethod
    def reset_instance(cls):
        """重置单例实例（主要用于测试）"""
        with cls._lock:
            cls._instance = None
            cls._initialized = False

    @handle_file_errors
    def add_detection(
        self,
        image: np.ndarray,
        detections: List[Dict[str, Any]],
        source: str = "",
        model_path: str = "",
        timestamp: Optional[float] = None,
    ):
        """
        添加检测记录

        Args:
            image: 检测图像
            detections: 检测结果列表 [{'class': str, 'confidence': float, 'bbox': [x1,y1,x2,y2]}, ...]
            source: 数据源（文件路径或摄像头ID）
            model_path: 使用的模型路径
            timestamp: 时间戳（默认当前时间）
        """
        if timestamp is None:
            timestamp = datetime.now().timestamp()

        # 保存图像
        image_dir = self.history_file.parent / "detection_images"
        image_dir.mkdir(parents=True, exist_ok=True)

        image_filename = f"det_{int(timestamp * 1000)}.jpg"
        image_path = image_dir / image_filename
        cv2.imwrite(str(image_path), image)

        # 创建记录
        record = {
            "timestamp": timestamp,
            "datetime": datetime.fromtimestamp(timestamp).isoformat(),
            "source": source,
            "model_path": model_path,
            "image_path": str(image_path),
            "detections": detections,
            "detection_count": len(detections),
        }

        self.history.append(record)

        # 限制记录数
        if len(self.history) > self.max_records:
            # 删除最旧的记录和对应的图像
            old_record = self.history.pop(0)
            try:
                Path(old_record["image_path"]).unlink()
            except Exception as e:
                # 旧图像删除失败，不影响主流程
                self.logger.debug(f"旧图像删除失败: {e}")

        # 保存历史
        self.save_history()

    def get_history(
        self,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        source: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        获取历史记录

        Args:
            start_time: 开始时间戳
            end_time: 结束时间戳
            source: 数据源过滤
            limit: 限制返回数量

        Returns:
            历史记录列表
        """
        filtered = self.history

        if start_time:
            filtered = [r for r in filtered if r["timestamp"] >= start_time]

        if end_time:
            filtered = [r for r in filtered if r["timestamp"] <= end_time]

        if source:
            filtered = [r for r in filtered if r["source"] == source]

        # 按时间倒序排列（最新的在前）
        filtered.sort(key=lambda x: x["timestamp"], reverse=True)

        if limit:
            filtered = filtered[:limit]

        return filtered

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        if not self.history:
            return {"total_records": 0, "total_detections": 0, "sources": [], "time_range": None}

        total_detections = sum(r["detection_count"] for r in self.history)
        sources = list(set(r["source"] for r in self.history))
        timestamps = [r["timestamp"] for r in self.history]

        return {
            "total_records": len(self.history),
            "total_detections": total_detections,
            "average_detections_per_record": total_detections / len(self.history) if self.history else 0,
            "sources": sources,
            "time_range": {
                "start": datetime.fromtimestamp(min(timestamps)).isoformat() if timestamps else None,
                "end": datetime.fromtimestamp(max(timestamps)).isoformat() if timestamps else None,
            },
        }

    @handle_file_errors
    def save_history(self):
        """保存历史记录到文件"""
        try:
            self.history_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.history_file, "w", encoding="utf-8") as f:
                json.dump(self.history, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.logger.error(f"保存检测历史失败: {e}")

    def load_history(self, silent: bool = False, force_reload: bool = False):
        """
        从文件加载历史记录

        Args:
            silent: 是否静默加载（不输出日志）
            force_reload: 是否强制重新加载（即使已加载过）
        """
        # 如果已经加载过且不是强制重新加载，直接返回
        if self._load_count > 0 and not force_reload:
            return

        try:
            if self.history_file.exists():
                with open(self.history_file, "r", encoding="utf-8") as f:
                    self.history = json.load(f)
                self._load_count += 1

                # 只在第一次加载时输出日志，避免重复日志
                if not silent and self._load_count == 1:
                    self.logger.info(f"已加载 {len(self.history)} 条检测历史记录")
            else:
                # 文件不存在，初始化空列表
                self.history = []
                self._load_count += 1
                if not silent and self._load_count == 1:
                    self.logger.debug("检测历史文件不存在，使用空历史记录")
        except Exception as e:
            self.logger.warning(f"加载检测历史失败: {e}")
            self.history = []
            self._load_count += 1

    @handle_file_errors
    def clear_history(self):
        """清空历史记录"""
        # 删除所有图像
        for record in self.history:
            try:
                Path(record["image_path"]).unlink()
            except Exception as e:
                # 图像删除失败，不影响清空流程
                self.logger.debug(f"图像删除失败: {e}")

        self.history.clear()
        self.save_history()
        self.logger.info("检测历史已清空")

    @handle_file_errors
    def export_history(self, output_path: str, format: str = "json"):
        """
        导出历史记录

        Args:
            output_path: 输出路径
            format: 导出格式 ('json', 'csv')
        """
        try:
            if format == "json":
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(self.history, f, indent=2, ensure_ascii=False)
            elif format == "csv":
                import csv

                with open(output_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(["时间", "数据源", "模型路径", "检测数量", "检测详情"])
                    for record in self.history:
                        detections_str = json.dumps(record["detections"], ensure_ascii=False)
                        writer.writerow(
                            [
                                record["datetime"],
                                record["source"],
                                record["model_path"],
                                record["detection_count"],
                                detections_str,
                            ]
                        )
            self.logger.info(f"历史记录已导出到: {output_path}")
        except Exception as e:
            self.logger.error(f"导出历史记录失败: {e}")

    def _find_record_index(self, timestamp: float) -> Optional[int]:
        """按时间戳定位记录索引（精确匹配优先，失败则用近似匹配）"""
        if not self.history:
            return None
        # 先精确匹配
        for i, r in enumerate(self.history):
            if r.get("timestamp") == timestamp:
                return i
        # 再做近似匹配（避免浮点误差）
        try:
            for i, r in enumerate(self.history):
                ts = r.get("timestamp")
                if ts is None:
                    continue
                if abs(float(ts) - float(timestamp)) < 1e-3:
                    return i
        except Exception as _e:
            self.logger.debug("Detection history lookup failed: %s", _e, exc_info=True)
        return None

    def update_record(self, timestamp: float, new_record: Dict[str, Any]) -> bool:
        """更新一条历史记录并落盘"""
        idx = self._find_record_index(timestamp)
        if idx is None:
            return False
        # 保留 timestamp 作为主键
        new_record = dict(new_record)
        new_record["timestamp"] = self.history[idx].get("timestamp", timestamp)
        self.history[idx] = new_record
        self.save_history()
        return True

    def delete_record(self, timestamp: float) -> bool:
        """删除一条历史记录（并尝试删除对应图片）"""
        idx = self._find_record_index(timestamp)
        if idx is None:
            return False
        record = self.history.pop(idx)
        try:
            image_path = record.get("image_path")
            if image_path:
                Path(image_path).unlink()
        except Exception as e:
            self.logger.debug(f"历史图像删除失败: {e}")
        self.save_history()
        return True
