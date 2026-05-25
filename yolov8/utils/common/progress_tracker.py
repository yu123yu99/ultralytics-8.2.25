#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量处理进度跟踪模块
提供详细的进度显示、ETA计算、速度统计和进度持久化
"""

import time
import json
import logging
from typing import Optional, Callable, Dict, Any
from pathlib import Path
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta


@dataclass
class ProgressInfo:
    """进度信息"""

    total: int
    completed: int
    failed: int
    start_time: float
    last_update_time: float
    speed_history: list  # 最近N次的速度记录

    @property
    def percentage(self) -> float:
        """完成百分比"""
        return (self.completed / self.total * 100) if self.total > 0 else 0.0

    @property
    def elapsed_time(self) -> float:
        """已用时间（秒）"""
        return time.time() - self.start_time

    @property
    def average_speed(self) -> float:
        """平均速度（项/秒）"""
        if self.elapsed_time > 0:
            return self.completed / self.elapsed_time
        return 0.0

    @property
    def recent_speed(self) -> float:
        """最近速度（项/秒）"""
        if self.speed_history:
            return sum(self.speed_history) / len(self.speed_history)
        return 0.0

    @property
    def estimated_remaining_time(self) -> float:
        """预计剩余时间（秒）"""
        remaining = self.total - self.completed
        if remaining <= 0:
            return 0.0

        speed = self.recent_speed if self.speed_history else self.average_speed
        if speed > 0:
            return remaining / speed
        return 0.0


class ProgressTracker:
    """
    进度跟踪器
    提供详细的进度显示和统计
    """

    def __init__(
        self,
        total: int,
        description: str = "处理中",
        persist: bool = False,
        persist_file: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
        show_bar: bool = True,
        show_eta: bool = True,
        show_speed: bool = True,
    ):
        """
        初始化进度跟踪器

        Args:
            total: 总任务数
            description: 任务描述
            persist: 是否持久化进度
            persist_file: 持久化文件路径
            logger: 日志记录器
            show_bar: 是否显示进度条
            show_eta: 是否显示预计剩余时间
            show_speed: 是否显示处理速度
        """
        self.total = total
        self.description = description
        self.persist = persist
        self.persist_file = Path(persist_file) if persist_file else None
        self.logger = logger or logging.getLogger(__name__)
        self.show_bar = show_bar
        self.show_eta = show_eta
        self.show_speed = show_speed

        # ✅ 新增：进度跟踪统计
        self._tracker_start_time = time.time()
        self._items_completed = 0
        self._items_failed = 0

        # 进度信息
        self.progress = ProgressInfo(
            total=total, completed=0, failed=0, start_time=time.time(), last_update_time=time.time(), speed_history=[]
        )

        # 尝试导入tqdm
        try:
            from tqdm import tqdm

            self.tqdm_available = True
            self.tqdm = tqdm
        except ImportError:
            self.tqdm_available = False
            self.logger.debug("tqdm未安装，使用简单进度显示")

        # 初始化tqdm进度条
        if self.tqdm_available and self.show_bar:
            self.pbar = self.tqdm(
                total=total,
                desc=description,
                unit="项",
                ncols=100,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
            )
        else:
            self.pbar = None

        # 加载持久化的进度
        if self.persist:
            self._load_progress()

    def _load_progress(self):
        """加载持久化的进度"""
        if self.persist_file and self.persist_file.exists():
            try:
                with open(self.persist_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.progress.completed = data.get("completed", 0)
                    self.progress.failed = data.get("failed", 0)
                    self.progress.start_time = data.get("start_time", time.time())
                    self.logger.info(f"已恢复进度: {self.progress.completed}/{self.total}")
            except Exception as e:
                self.logger.warning(f"加载进度失败: {e}")

    def _save_progress(self):
        """保存进度"""
        if self.persist and self.persist_file:
            try:
                self.persist_file.parent.mkdir(parents=True, exist_ok=True)
                data = {
                    "total": self.total,
                    "completed": self.progress.completed,
                    "failed": self.progress.failed,
                    "start_time": self.progress.start_time,
                    "last_update_time": time.time(),
                }
                with open(self.persist_file, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
            except Exception as e:
                self.logger.warning(f"保存进度失败: {e}")

    def update(self, n: int = 1, failed: int = 0):
        """
        更新进度

        Args:
            n: 完成的数量
            failed: 失败的数量
        """
        self.progress.completed += n
        self.progress.failed += failed

        # ✅ 新增：更新统计
        self._items_completed += n
        self._items_failed += failed

        # 计算速度
        current_time = time.time()
        time_delta = current_time - self.progress.last_update_time

        if time_delta > 0:
            speed = n / time_delta
            self.progress.speed_history.append(speed)
            # 只保留最近10次速度记录
            if len(self.progress.speed_history) > 10:
                self.progress.speed_history.pop(0)

        self.progress.last_update_time = current_time

        # 更新tqdm进度条
        if self.pbar:
            self.pbar.update(n)
            if failed > 0:
                self.pbar.set_postfix({"failed": self.progress.failed, "speed": f"{self.progress.recent_speed:.2f}/s"})

        # 保存进度
        if self.persist:
            self._save_progress()

    def get_status(self) -> Dict[str, Any]:
        """
        获取当前状态

        Returns:
            状态字典
        """
        eta_seconds = self.progress.estimated_remaining_time
        eta_str = str(timedelta(seconds=int(eta_seconds))) if eta_seconds > 0 else "计算中..."

        return {
            "total": self.total,
            "completed": self.progress.completed,
            "failed": self.progress.failed,
            "percentage": self.progress.percentage,
            "elapsed_time": self.progress.elapsed_time,
            "average_speed": self.progress.average_speed,
            "recent_speed": self.progress.recent_speed,
            "estimated_remaining_time": eta_seconds,
            "eta_string": eta_str,
        }

    def print_status(self):
        """打印当前状态"""
        status = self.get_status()
        elapsed_str = str(timedelta(seconds=int(status["elapsed_time"])))

        msg = f"{self.description}: {status['completed']}/{status['total']} "
        msg += f"({status['percentage']:.1f}%) "

        if self.show_speed:
            msg += f"速度: {status['recent_speed']:.2f}/s "

        if self.show_eta and status["estimated_remaining_time"] > 0:
            msg += f"剩余: {status['eta_string']} "

        msg += f"已用: {elapsed_str}"

        if status["failed"] > 0:
            msg += f" 失败: {status['failed']}"

        self.logger.info(msg)

    def close(self):
        """关闭进度跟踪器"""
        if self.pbar:
            self.pbar.close()

        # 打印最终统计
        status = self.get_status()
        self.logger.info(
            f"{self.description}完成: {status['completed']}/{status['total']}, "
            f"失败: {status['failed']}, "
            f"总耗时: {str(timedelta(seconds=int(status['elapsed_time'])))}, "
            f"平均速度: {status['average_speed']:.2f}/s"
        )

        # 清理持久化文件
        if self.persist and self.persist_file and self.persist_file.exists():
            try:
                self.persist_file.unlink()
            except Exception as _e:
                self.logger.debug("Progress persistence cleanup failed: %s", _e, exc_info=True)
    def __enter__(self):
        """上下文管理器入口"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.close()

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取进度跟踪统计信息（增强版：新增功能）

        Returns:
            统计字典
        """
        elapsed_time = time.time() - self._tracker_start_time
        stats = {
            "total_items": self.total,
            "completed_items": self._items_completed,
            "failed_items": self._items_failed,
            "completion_rate": (self._items_completed / self.total * 100) if self.total > 0 else 0.0,
            "failure_rate": (self._items_failed / self.total * 100) if self.total > 0 else 0.0,
            "elapsed_time": elapsed_time,
            "average_speed": self._items_completed / elapsed_time if elapsed_time > 0 else 0.0,
            "current_progress": self.progress.percentage,
            "estimated_remaining_time": self.progress.estimated_remaining_time,
        }
        return stats

    def reset_statistics(self):
        """重置统计信息（增强版：新增功能）"""
        self._tracker_start_time = time.time()
        self._items_completed = 0
        self._items_failed = 0
        self.progress.completed = 0
        self.progress.failed = 0
        self.progress.start_time = time.time()
        self.progress.last_update_time = time.time()
        self.progress.speed_history = []
        self.logger.info("进度跟踪器统计信息已重置。")


def create_progress_tracker(
    total: int,
    description: str = "处理中",
    persist: bool = False,
    persist_file: Optional[str] = None,
    logger: Optional[logging.Logger] = None,
    show_bar: bool = True,
    show_eta: bool = True,
    show_speed: bool = True,
) -> ProgressTracker:
    """
    创建进度跟踪器实例

    Args:
        total: 总任务数
        description: 任务描述
        persist: 是否持久化进度
        persist_file: 持久化文件路径
        logger: 日志记录器
        show_bar: 是否显示进度条
        show_eta: 是否显示预计剩余时间
        show_speed: 是否显示处理速度

    Returns:
        ProgressTracker实例
    """
    return ProgressTracker(
        total=total,
        description=description,
        persist=persist,
        persist_file=persist_file,
        logger=logger,
        show_bar=show_bar,
        show_eta=show_eta,
        show_speed=show_speed,
    )
