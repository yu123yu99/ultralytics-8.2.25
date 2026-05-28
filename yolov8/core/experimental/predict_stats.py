#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# EXPERIMENTAL: not production-ready
"""
预测统计子模块

从 `core/predict.py` 中拆分出的统计逻辑，负责管理预测过程中产生的全局统计数据。
"""
from threading import Lock
from typing import Any, Dict

from yolov8.utils.common.standardized_logger import get_logger

logger = get_logger(__name__)


# 预测统计（使用互斥锁保证线程安全）
_prediction_stats_lock = Lock()
_prediction_stats: Dict[str, float] = {
    "total_predictions": 0,
    "successful_predictions": 0,
    "failed_predictions": 0,
    "total_prediction_time": 0.0,
    "total_images_processed": 0,
    "total_detections": 0,
    "cache_hits": 0,
    "cache_misses": 0,
}


def update_prediction_stat(key: str, delta: float = 1.0) -> None:
    """线程安全地更新预测统计值"""
    with _prediction_stats_lock:
        if key not in _prediction_stats:
            logger.debug("[predict_stats] ignored unknown stat key: %s", key)
            return
        _prediction_stats[key] += delta


def get_prediction_stats_snapshot() -> Dict[str, float]:
    """获取预测统计的快照，避免读取过程中被更新"""
    with _prediction_stats_lock:
        return dict(_prediction_stats)


def get_statistics() -> Dict[str, Any]:
    """
    获取预测统计信息（供外部调用）
    """
    stats_snapshot = get_prediction_stats_snapshot()
    total_predictions = stats_snapshot["total_predictions"]
    total_images_processed = stats_snapshot["total_images_processed"]
    total_detections = stats_snapshot["total_detections"]
    cache_hits = stats_snapshot["cache_hits"]
    cache_misses = stats_snapshot["cache_misses"]

    return {
        "total_predictions": total_predictions,
        "successful_predictions": stats_snapshot["successful_predictions"],
        "failed_predictions": stats_snapshot["failed_predictions"],
        "success_rate": stats_snapshot["successful_predictions"] / total_predictions if total_predictions > 0 else 0.0,
        "total_prediction_time": stats_snapshot["total_prediction_time"],
        "average_prediction_time": (
            stats_snapshot["total_prediction_time"] / total_predictions if total_predictions > 0 else 0.0
        ),
        "total_images_processed": total_images_processed,
        "total_detections": total_detections,
        "average_detections_per_image": (
            total_detections / total_images_processed if total_images_processed > 0 else 0.0
        ),
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "cache_hit_rate": cache_hits / (cache_hits + cache_misses) if (cache_hits + cache_misses) > 0 else 0.0,
    }


def reset_prediction_stats() -> None:
    """将所有预测统计数据重置为初始值（线程安全）"""
    global _prediction_stats
    with _prediction_stats_lock:
        _prediction_stats = {
            "total_predictions": 0,
            "successful_predictions": 0,
            "failed_predictions": 0,
            "total_prediction_time": 0.0,
            "total_images_processed": 0,
            "total_detections": 0,
            "cache_hits": 0,
            "cache_misses": 0,
        }
    logger.debug("[predict_stats] 预测统计数据已重置")
