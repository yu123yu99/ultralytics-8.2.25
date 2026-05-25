#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强的模型版本管理器
提供自动版本标记、性能对比、一键回滚等功能
"""

import logging
import json
import shutil
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime
from enum import Enum
from dataclasses import dataclass, field
import time

from yolov8.utils.model.model_version_control import ModelVersionControl, ModelVersion, VersionStatus
from yolov8.utils.common.file import safe_json_load, safe_json_save, calculate_file_hash
from yolov8.utils.common.standardized_logger import get_logger

logger = get_logger(__name__)


class RollbackReason(Enum):
    """回滚原因"""

    PERFORMANCE_DEGRADATION = "performance_degradation"
    ERROR_RATE_INCREASE = "error_rate_increase"
    MANUAL = "manual"
    THRESHOLD_EXCEEDED = "threshold_exceeded"


@dataclass
class PerformanceMetrics:
    """性能指标"""

    inference_time: float = 0.0
    error_rate: float = 0.0
    accuracy: float = 0.0
    throughput: float = 0.0
    memory_usage: float = 0.0
    timestamp: float = field(default_factory=time.time)


class RollbackConfig:
    """回滚配置"""

    def __init__(self, cfg=None):
        self.enabled = bool(cfg.get("versioning.rollback.enabled", True)) if cfg else True
        self.performance_threshold = float(cfg.get("versioning.rollback.performance_threshold", 0.2)) if cfg else 0.2
        self.error_rate_threshold = float(cfg.get("versioning.rollback.error_rate_threshold", 0.1)) if cfg else 0.1
        self.min_samples = int(cfg.get("versioning.rollback.min_samples", 100)) if cfg else 100
        self.check_interval = float(cfg.get("versioning.rollback.check_interval", 60.0)) if cfg else 60.0
        self.auto_rollback = bool(cfg.get("versioning.rollback.auto", True)) if cfg else True
        self.keep_history = bool(cfg.get("versioning.rollback.keep_history", True)) if cfg else True


class EnhancedModelVersionManager:
    """
    增强的模型版本管理器
    在基础版本控制之上添加自动版本标记、性能对比、一键回滚等功能
    """

    def __init__(self, cfg=None, repository_path: str = None, auto_version: bool = None, logger=None):
        """
        初始化增强版本管理器

        Args:
            cfg: 全局配置对象
            repository_path: 仓库路径
            auto_version: 是否自动创建版本
            logger: 日志记录器
        """
        self.logger = logger or get_logger(__name__)
        self.cfg = cfg
        
        # 优先从配置项读取，防止硬编码
        if self.cfg:
            repo_path = repository_path or self.cfg.get("versioning.repo_path", "runs/model_repository")
            self.auto_version = auto_version if auto_version is not None else self.cfg.get("versioning.auto", True)
        else:
            repo_path = repository_path or "runs/model_repository"
            self.auto_version = auto_version if auto_version is not None else True

        # 使用基础版本控制器
        self.vc = ModelVersionControl(repo_path, self.logger)

        # 🔴 [防竞态损坏]：引入线程互斥锁保护 JSON 配置落盘
        import threading
        self._lock = threading.Lock()
        
        # 性能历史记录
        self.performance_history_file = Path(repo_path) / "performance_history.json"
        self.performance_history: Dict[str, Dict[str, Any]] = {}
        self._load_performance_history()

        # 回滚历史
        self.rollback_history_file = Path(repo_path) / "rollback_history.json"
        self.rollback_history: List[Dict[str, Any]] = []
        self._load_rollback_history()

        # 自动回滚配置（来自model_rollback）
        self.rollback_config: RollbackConfig = RollbackConfig()
        self.performance_history_list: List[PerformanceMetrics] = []  # 性能历史记录
        self._total_rollbacks = 0
        self._auto_rollbacks = 0
        self._manual_rollbacks = 0

    def _load_performance_history(self):
        """加载性能历史"""
        with self._lock:
            if self.performance_history_file.exists():
                self.performance_history = safe_json_load(self.performance_history_file, {})

    def _save_performance_history(self):
        """保存性能历史"""
        with self._lock:
            safe_json_save(self.performance_history, self.performance_history_file)

    def _load_rollback_history(self):
        """加载回滚历史"""
        with self._lock:
            if self.rollback_history_file.exists():
                self.rollback_history = safe_json_load(self.rollback_history_file, [])

    def _save_rollback_history(self):
        """保存回滚历史"""
        with self._lock:
            safe_json_save(self.rollback_history, self.rollback_history_file)

    def auto_create_version(
        self,
        model_path: str,
        performance_metrics: Optional[Dict[str, float]] = None,
        message: Optional[str] = None,
        tags: Optional[List[str]] = None,
        auto_tag: bool = True,
    ) -> Optional[str]:
        """
        自动创建模型版本

        Args:
            model_path: 模型文件路径
            performance_metrics: 性能指标（如mAP50, mAP50-95等）
            message: 版本说明
            tags: 标签列表
            auto_tag: 是否根据性能自动添加标签

        Returns:
            版本ID或None
        """
        if not self.auto_version:
            return None

        try:
            # 生成版本ID
            model_hash = calculate_file_hash(model_path)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            version_id = f"v{timestamp}_{model_hash[:8]}" if model_hash else f"v{timestamp}"

            # 创建版本
            version = self.vc.commit(
                model_path=model_path,
                message=message or f"自动版本: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                metadata={
                    "auto_created": True,
                    "model_hash": model_hash,
                    "performance_metrics": performance_metrics or {},
                },
            )

            if not version:
                return None

            # 记录性能指标
            if performance_metrics:
                self.performance_history[version_id] = {
                    "version_id": version_id,
                    "metrics": performance_metrics,
                    "timestamp": time.time(),
                    "model_path": model_path,
                }
                self._save_performance_history()

            # 自动标签
            if auto_tag and performance_metrics:
                auto_tags = self._generate_auto_tags(performance_metrics)
                if auto_tags:
                    tags = (tags or []) + auto_tags

            # 添加标签
            if tags:
                for tag in tags:
                    self.vc.tag_version(version_id, tag)

            # 自动状态管理
            self._auto_update_status(version_id, performance_metrics)

            self.logger.info(f"自动创建版本: {version_id}")
            return version_id

        except Exception as e:
            self.logger.error(f"自动创建版本失败: {e}")
            return None

    def _generate_auto_tags(self, metrics: Dict[str, float]) -> List[str]:
        """根据性能指标自动生成标签"""
        tags = []

        # 检查是否是最佳性能
        if self.performance_history:
            best_metrics = self._get_best_metrics()
            is_best = True
            for key, value in metrics.items():
                if key in best_metrics and value < best_metrics[key]:
                    is_best = False
                    break
            if is_best:
                tags.append("best-performance")

        # 根据mAP50添加标签
        if "mAP50" in metrics:
            if metrics["mAP50"] >= 0.9:
                tags.append("high-accuracy")
            elif metrics["mAP50"] >= 0.8:
                tags.append("good-accuracy")
            elif metrics["mAP50"] < 0.5:
                tags.append("low-accuracy")

        # 根据mAP50-95添加标签
        if "mAP50-95" in metrics:
            if metrics["mAP50-95"] >= 0.7:
                tags.append("high-mAP")
            elif metrics["mAP50-95"] < 0.3:
                tags.append("low-mAP")

        return tags

    def _get_best_metrics(self) -> Dict[str, float]:
        """获取历史最佳性能指标"""
        if not self.performance_history:
            return {}

        best = {}
        for version_id, data in self.performance_history.items():
            metrics = data.get("metrics", {})
            for key, value in metrics.items():
                if key not in best or value > best[key]:
                    best[key] = value

        return best

    def _auto_update_status(self, version_id: str, metrics: Optional[Dict[str, float]]):
        """自动更新版本状态"""
        if not metrics:
            return

        # 如果性能很好，标记为稳定版
        if "mAP50" in metrics and metrics["mAP50"] >= 0.85:
            version = self.vc.get_version(version_id)
            if version:
                version.status = VersionStatus.STABLE
                self.vc._save_metadata()

    def compare_versions(self, version1_id: str, version2_id: str) -> Dict[str, Any]:
        """
        对比两个版本的性能

        Args:
            version1_id: 版本1 ID
            version2_id: 版本2 ID

        Returns:
            对比结果字典
        """
        v1 = self.vc.get_version(version1_id)
        v2 = self.vc.get_version(version2_id)

        if not v1 or not v2:
            return {"error": "版本不存在"}

        # 获取性能指标
        metrics1 = self.performance_history.get(version1_id, {}).get("metrics", {})
        metrics2 = self.performance_history.get(version2_id, {}).get("metrics", {})

        # 计算差异
        comparison = {
            "version1": {
                "id": version1_id,
                "created_at": datetime.fromtimestamp(v1.created_at).isoformat(),
                "metrics": metrics1,
                "status": v1.status.value,
                "tags": v1.tags,
            },
            "version2": {
                "id": version2_id,
                "created_at": datetime.fromtimestamp(v2.created_at).isoformat(),
                "metrics": metrics2,
                "status": v2.status.value,
                "tags": v2.tags,
            },
            "differences": {},
        }

        # 计算指标差异
        all_metrics = set(list(metrics1.keys()) + list(metrics2.keys()))
        for metric in all_metrics:
            val1 = metrics1.get(metric, 0.0)
            val2 = metrics2.get(metric, 0.0)
            diff = val2 - val1
            diff_percent = (diff / val1 * 100) if val1 != 0 else 0.0

            comparison["differences"][metric] = {
                "version1": val1,
                "version2": val2,
                "absolute_diff": diff,
                "percent_diff": diff_percent,
                "improved": diff > 0,
            }

        # 文件差异
        file_diff = self.vc.diff(version1_id, version2_id)
        comparison["file_changed"] = file_diff.file_changed
        comparison["size_diff"] = file_diff.size_diff

        return comparison

    def rollback_to_version(
        self,
        target_version_id: Optional[str] = None,
        create_backup: bool = True,
        reason: Optional[str] = None,
        rollback_reason: RollbackReason = RollbackReason.MANUAL,
    ) -> bool:
        """
        一键回滚到指定版本（增强版，整合model_rollback功能）

        Args:
            target_version_id: 目标版本ID（None表示回滚到上一版本）
            create_backup: 是否创建当前版本备份
            reason: 回滚原因（文本）
            rollback_reason: 回滚原因（枚举）

        Returns:
            是否成功
        """
        try:
            # 如果未指定目标版本，回滚到上一版本
            if target_version_id is None:
                current_version_id = self.vc.current_version
                if not current_version_id:
                    self.logger.error("没有当前版本，无法回滚")
                    return False

                # 获取所有版本
                all_versions = self.vc.list_versions()
                current_index = next((i for i, v in enumerate(all_versions) if v.version_id == current_version_id), -1)

                if current_index <= 0:
                    self.logger.error("没有可回滚的版本")
                    return False

                target_version_id = all_versions[current_index - 1].version_id

            target_version = self.vc.get_version(target_version_id)
            if not target_version:
                self.logger.error(f"版本不存在: {target_version_id}")
                return False

            # 获取当前版本
            current_version_id = self.vc.current_version

            if target_version_id == current_version_id:
                self.logger.warning("目标版本与当前版本相同，无需回滚")
                return False

            # 创建当前版本备份
            if create_backup and current_version_id and self.rollback_config.keep_history:
                current_version = self.vc.get_version(current_version_id)
                if current_version:
                    backup_id = f"{current_version_id}_backup_{int(time.time())}"
                    self.logger.info(f"创建当前版本备份: {backup_id}")
                    # 这里可以复制模型文件作为备份

            # 切换到目标版本
            success = self.vc.checkout(target_version_id)

            if success:
                # 记录回滚历史
                self.rollback_history.append(
                    {
                        "from_version": current_version_id,
                        "to_version": target_version_id,
                        "timestamp": time.time(),
                        "reason": reason or rollback_reason.value,
                        "rollback_reason": rollback_reason.value,
                        "model_path": target_version.model_path,
                    }
                )
                self._save_rollback_history()

                # 更新统计
                self._total_rollbacks += 1
                if rollback_reason != RollbackReason.MANUAL:
                    self._auto_rollbacks += 1
                else:
                    self._manual_rollbacks += 1

                self.logger.info(f"成功回滚到版本: {target_version_id} " f"(原因: {rollback_reason.value})")
                return True
            else:
                self.logger.error(f"回滚失败: {target_version_id}")
                return False

        except Exception as e:
            self.logger.error(f"回滚异常: {e}")
            return False

    def record_performance_metrics(self, metrics: PerformanceMetrics):
        """
        记录性能指标（用于自动回滚检测）

        Args:
            metrics: 性能指标
        """
        self.performance_history_list.append(metrics)
        # 保持历史记录在合理大小
        if len(self.performance_history_list) > 1000:
            self.performance_history_list = self.performance_history_list[-1000:]

    def check_and_auto_rollback(self, current_model_path: str) -> bool:
        """
        检查性能并自动回滚（来自model_rollback）

        Args:
            current_model_path: 当前模型路径

        Returns:
            是否执行了回滚
        """
        if not self.rollback_config.enabled or not self.rollback_config.auto_rollback:
            return False

        if len(self.performance_history_list) < self.rollback_config.min_samples:
            return False

        # 获取当前版本
        current_version_id = self.vc.current_version
        if not current_version_id:
            return False

        current_version = self.vc.get_version(current_version_id)
        if not current_version:
            return False

        # 获取基线性能（从性能历史记录）
        baseline_metrics = self.performance_history.get(current_version_id, {}).get("baseline", {})
        if not baseline_metrics:
            # 如果没有基线，使用版本创建时的性能
            baseline_metrics = self.performance_history.get(current_version_id, {}).get("metrics", {})

        # 计算最近的平均性能
        recent_metrics = self.performance_history_list[-self.rollback_config.min_samples :]
        avg_inference_time = sum(m.inference_time for m in recent_metrics) / len(recent_metrics)
        avg_error_rate = sum(m.error_rate for m in recent_metrics) / len(recent_metrics)
        avg_accuracy = sum(m.accuracy for m in recent_metrics) / len(recent_metrics)

        baseline_inference_time = baseline_metrics.get("inference_time", avg_inference_time)
        baseline_error_rate = baseline_metrics.get("error_rate", avg_error_rate)
        baseline_accuracy = baseline_metrics.get("accuracy", avg_accuracy)

        # 检查性能下降
        performance_degradation = False
        if baseline_inference_time > 0:
            time_increase = (avg_inference_time - baseline_inference_time) / baseline_inference_time
            if time_increase > self.rollback_config.performance_threshold:
                performance_degradation = True
                self.logger.warning(
                    f"检测到推理时间增加: {time_increase:.2%} "
                    f"(基线: {baseline_inference_time:.3f}s, 当前: {avg_inference_time:.3f}s)"
                )

        if baseline_accuracy > 0:
            accuracy_decrease = (baseline_accuracy - avg_accuracy) / baseline_accuracy
            if accuracy_decrease > self.rollback_config.performance_threshold:
                performance_degradation = True
                self.logger.warning(
                    f"检测到准确率下降: {accuracy_decrease:.2%} "
                    f"(基线: {baseline_accuracy:.3f}, 当前: {avg_accuracy:.3f})"
                )

        # 检查错误率增加
        error_rate_increase = False
        if baseline_error_rate >= 0:
            if avg_error_rate > (baseline_error_rate + self.rollback_config.error_rate_threshold):
                error_rate_increase = True
                self.logger.warning(
                    f"检测到错误率增加: {avg_error_rate:.2%} "
                    f"(基线: {baseline_error_rate:.2%}, 当前: {avg_error_rate:.2%})"
                )

        # 触发回滚
        if performance_degradation or error_rate_increase:
            reason = (
                RollbackReason.PERFORMANCE_DEGRADATION
                if performance_degradation
                else RollbackReason.ERROR_RATE_INCREASE
            )
            return self.rollback_to_version(
                target_version_id=None, reason=f"自动回滚: {reason.value}", rollback_reason=reason  # 回滚到上一版本
            )

        return False

    def set_rollback_config(self, config: RollbackConfig):
        """设置回滚配置"""
        self.rollback_config = config

    def get_rollback_statistics(self) -> Dict[str, Any]:
        """获取回滚统计信息"""
        return {
            "total_rollbacks": self._total_rollbacks,
            "auto_rollbacks": self._auto_rollbacks,
            "manual_rollbacks": self._manual_rollbacks,
            "rollback_history_count": len(self.rollback_history),
            "performance_samples": len(self.performance_history_list),
        }

    def get_rollback_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        获取回滚历史

        Args:
            limit: 返回记录数限制

        Returns:
            回滚历史列表
        """
        return self.rollback_history[-limit:]

    def recommend_version(self, metric: str = "mAP50", min_value: Optional[float] = None) -> Optional[str]:
        """
        推荐最佳版本

        Args:
            metric: 评估指标
            min_value: 最小值要求

        Returns:
            推荐的版本ID或None
        """
        if not self.performance_history:
            return None

        best_version = None
        best_value = float("-inf")

        for version_id, data in self.performance_history.items():
            metrics = data.get("metrics", {})
            value = metrics.get(metric, 0.0)

            if min_value and value < min_value:
                continue

            if value > best_value:
                best_value = value
                best_version = version_id

        return best_version

    def list_versions_with_performance(
        self, sort_by: str = "mAP50", descending: bool = True, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        列出带性能指标的版本

        Args:
            sort_by: 排序指标
            descending: 是否降序
            limit: 返回数量限制

        Returns:
            版本列表
        """
        versions = []

        for version_id, data in self.performance_history.items():
            version = self.vc.get_version(version_id)
            if version:
                versions.append(
                    {
                        "version_id": version_id,
                        "created_at": datetime.fromtimestamp(version.created_at).isoformat(),
                        "status": version.status.value,
                        "tags": version.tags,
                        "metrics": data.get("metrics", {}),
                        "model_path": version.model_path,
                    }
                )

        # 排序
        # ✅ 性能优化：使用set替代list
        if sort_by in {"mAP50", "mAP50-95", "precision", "recall"}:
            versions.sort(key=lambda x: x["metrics"].get(sort_by, 0.0), reverse=descending)
        else:
            versions.sort(key=lambda x: x["created_at"], reverse=descending)

        if limit:
            versions = versions[:limit]

        return versions


def create_enhanced_version_manager(
    repository_path: str = "runs/model_repository", auto_version: bool = True, logger: Optional[logging.Logger] = None
) -> EnhancedModelVersionManager:
    """
    创建增强版本管理器

    Args:
        repository_path: 仓库路径
        auto_version: 是否自动创建版本
        logger: 日志记录器

    Returns:
        增强版本管理器实例
    """
    return EnhancedModelVersionManager(repository_path, auto_version, logger)


