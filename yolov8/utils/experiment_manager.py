#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实验管理器模块
跟踪和管理训练实验，记录超参数和结果
"""

import json
import time
import logging
from typing import Dict, List, Optional, Any
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict
import hashlib


@dataclass
class Experiment:
    """实验记录"""

    experiment_id: str
    name: str
    description: str
    created_at: str
    status: str  # 'running', 'completed', 'failed', 'cancelled'
    hyperparameters: Dict[str, Any]
    metrics: Dict[str, float]
    model_path: Optional[str] = None
    config_path: Optional[str] = None
    notes: Optional[str] = None
    tags: List[str] = None


class ExperimentManager:
    """
    实验管理器
    跟踪和管理训练实验
    """

    def __init__(self, experiments_dir: Optional[str] = None, logger: Optional[logging.Logger] = None):
        """
        初始化实验管理器

        Args:
            experiments_dir: 实验存储目录
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)

        if experiments_dir is None:
            experiments_dir = "runs/experiments"

        self.experiments_dir = Path(experiments_dir)
        self.experiments_dir.mkdir(parents=True, exist_ok=True)

        self.metadata_file = self.experiments_dir / "experiments_metadata.json"
        self.experiments: Dict[str, Experiment] = {}

        # ✅ 新增：实验统计
        self._total_experiments = 0
        self._completed_experiments = 0
        self._failed_experiments = 0

        self._load_metadata()

    def _load_metadata(self):
        """加载实验元数据"""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for exp_data in data.get("experiments", []):
                        exp = Experiment(**exp_data)
                        self.experiments[exp.experiment_id] = exp
                self.logger.info(f"已加载 {len(self.experiments)} 个实验记录")
            except Exception as e:
                self.logger.warning(f"加载实验元数据失败: {e}")

    def _save_metadata(self):
        """保存实验元数据"""
        try:
            data = {
                "last_updated": datetime.now().isoformat(),
                "experiments": [asdict(exp) for exp in self.experiments.values()],
            }
            with open(self.metadata_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            self.logger.error(f"保存实验元数据失败: {e}")

    def create_experiment(
        self,
        name: str,
        description: str = "",
        hyperparameters: Optional[Dict[str, Any]] = None,
        tags: Optional[List[str]] = None,
    ) -> str:
        """
        创建新实验

        Args:
            name: 实验名称
            description: 实验描述
            hyperparameters: 超参数字典
            tags: 标签列表

        Returns:
            实验ID
        """
        # 生成实验ID
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_id_hash = hashlib.md5(f"{name}_{timestamp}".encode()).hexdigest()[:8]
        experiment_id = f"{timestamp}_{exp_id_hash}"

        experiment = Experiment(
            experiment_id=experiment_id,
            name=name,
            description=description,
            created_at=datetime.now().isoformat(),
            status="running",
            hyperparameters=hyperparameters or {},
            metrics={},
            tags=tags or [],
        )

        self.experiments[experiment_id] = experiment
        self._total_experiments += 1
        self._save_metadata()

        self.logger.info(f"创建实验: {name} (ID: {experiment_id})")
        return experiment_id

    def update_experiment(
        self,
        experiment_id: str,
        metrics: Optional[Dict[str, float]] = None,
        status: Optional[str] = None,
        model_path: Optional[str] = None,
        notes: Optional[str] = None,
    ):
        """
        更新实验

        Args:
            experiment_id: 实验ID
            metrics: 指标字典
            status: 状态
            model_path: 模型路径
            notes: 备注
        """
        if experiment_id not in self.experiments:
            self.logger.warning(f"实验不存在: {experiment_id}")
            return

        exp = self.experiments[experiment_id]

        if metrics:
            exp.metrics.update(metrics)

        if status:
            exp.status = status
            if status == "completed":
                self._completed_experiments += 1
            elif status == "failed":
                self._failed_experiments += 1

        if model_path:
            exp.model_path = model_path

        if notes:
            exp.notes = notes

        self._save_metadata()

    def get_experiment(self, experiment_id: str) -> Optional[Experiment]:
        """获取实验"""
        return self.experiments.get(experiment_id)

    def list_experiments(self, status: Optional[str] = None, tags: Optional[List[str]] = None) -> List[Experiment]:
        """
        列出实验

        Args:
            status: 状态过滤
            tags: 标签过滤

        Returns:
            实验列表
        """
        experiments = list(self.experiments.values())

        if status:
            experiments = [e for e in experiments if e.status == status]

        if tags:
            experiments = [e for e in experiments if any(tag in e.tags for tag in tags)]

        return sorted(experiments, key=lambda x: x.created_at, reverse=True)

    def compare_experiments(self, experiment_ids: List[str], metrics: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        比较多个实验

        Args:
            experiment_ids: 实验ID列表
            metrics: 要比较的指标列表

        Returns:
            比较结果字典
        """
        experiments = [self.experiments[eid] for eid in experiment_ids if eid in self.experiments]

        if not experiments:
            return {}

        if metrics is None:
            # 获取所有实验的共同指标
            all_metrics = set()
            for exp in experiments:
                all_metrics.update(exp.metrics.keys())
            metrics = list(all_metrics)

        comparison = {"experiments": [asdict(exp) for exp in experiments], "metrics_comparison": {}}

        for metric in metrics:
            values = [exp.metrics.get(metric) for exp in experiments]
            comparison["metrics_comparison"][metric] = {
                "values": values,
                "best": max(values) if values else None,
                "worst": min(values) if values else None,
                "average": sum(values) / len(values) if values else None,
            }

        return comparison

    def export_experiment_csv(self, output_path: str):
        """
        将实验元数据导出为CSV（方便 Excel 查看）
        """
        import csv
        try:
            with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                # 表头
                header = ["Experiment ID", "Name", "Status", "Created At", "Metrics", "Hyperparams"]
                writer.writerow(header)
                
                for exp in self.experiments.values():
                    metrics_str = " | ".join([f"{k}:{v:.4f}" for k, v in exp.metrics.items()])
                    hp_str = " | ".join([f"{k}:{v}" for k, v in exp.hyperparameters.items()])
                    writer.writerow([
                        exp.experiment_id,
                        exp.name,
                        exp.status,
                        exp.created_at,
                        metrics_str,
                        hp_str
                    ])
            self.logger.info(f"实验报告已导出至: {output_path}")
        except Exception as e:
            self.logger.error(f"导出实验CSV失败: {e}")

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取实验统计信息

        Returns:
            统计字典
        """
        return {
            "total_experiments": self._total_experiments,
            "completed_experiments": self._completed_experiments,
            "failed_experiments": self._failed_experiments,
            "running_experiments": sum(1 for e in self.experiments.values() if e.status == "running"),
            "success_rate": (
                self._completed_experiments / self._total_experiments if self._total_experiments > 0 else 0.0
            ),
        }

    def reset_statistics(self):
        """重置统计信息"""
        self._total_experiments = 0
        self._completed_experiments = 0
        self._failed_experiments = 0
        self.logger.info("实验管理器统计信息已重置。")

    def __enter__(self):
        """上下文管理器入口"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self._save_metadata()
        if self.logger:
            self.logger.info("实验管理器退出。")
        return False


def create_experiment_manager(
    experiments_dir: Optional[str] = None, logger: Optional[logging.Logger] = None
) -> ExperimentManager:
    """
    创建实验管理器实例

    Args:
        experiments_dir: 实验存储目录
        logger: 日志记录器

    Returns:
        ExperimentManager实例
    """
    return ExperimentManager(experiments_dir, logger)
