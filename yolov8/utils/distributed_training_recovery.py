from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional


class DistributedTrainingRecoveryMixin:
    def set_checkpoint_dir(self, checkpoint_dir: str):
        """
        设置检查点目录

        Args:
            checkpoint_dir: 检查点目录路径
        """
        self.checkpoint_dir = checkpoint_dir
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        self.logger.info(f"检查点目录已设置: {checkpoint_dir}")

    def save_checkpoint_info(self, checkpoint_path: str, metadata: Dict[str, Any]):
        """
        保存检查点信息

        Args:
            checkpoint_path: 检查点文件路径
            metadata: 元数据字典
        """
        if not self.checkpoint_dir:
            return

        info_file = Path(self.checkpoint_dir) / "checkpoint_info.json"
        info = {
            "checkpoint_path": checkpoint_path,
            "timestamp": datetime.now().isoformat(),
            "rank": self.rank,
            "world_size": self.world_size,
            "metadata": metadata,
        }

        with open(info_file, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2, ensure_ascii=False)

        self.last_checkpoint = checkpoint_path
        self.logger.debug(f"检查点信息已保存: {checkpoint_path}")

    def get_latest_checkpoint(self) -> Optional[str]:
        """
        获取最新的检查点路径

        Returns:
            检查点文件路径（如果存在）
        """
        if not self.checkpoint_dir:
            return None

        info_file = Path(self.checkpoint_dir) / "checkpoint_info.json"
        if not info_file.exists():
            return None

        try:
            with open(info_file, "r", encoding="utf-8") as f:
                info = json.load(f)
                return info.get("checkpoint_path")
        except Exception as e:
            self.logger.warning(f"读取检查点信息失败: {e}")
            return None

    def handle_training_failure(self, error: Exception, context: Dict[str, Any]) -> bool:
        """
        处理训练失败（容错恢复）

        Args:
            error: 异常对象
            context: 上下文信息

        Returns:
            是否应该重试
        """
        self.failure_count += 1

        failure_info = {
            "failure_count": self.failure_count,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "context": context,
            "timestamp": datetime.now().isoformat(),
            "checkpoint": self.last_checkpoint,
        }

        self.logger.error(f"训练失败 (第{self.failure_count}次): {error}")

        # 触发失败回调
        for callback in self.on_failure_callbacks:
            try:
                callback(failure_info)
            except Exception as e:
                self.logger.error(f"失败回调执行失败: {e}")

        # 判断是否应该重试
        if self.failure_count >= self.max_failures:
            self.logger.error(f"失败次数达到上限 ({self.max_failures})，停止重试")
            return False

        # 如果有检查点，尝试恢复
        if self.auto_resume and self.last_checkpoint:
            self.logger.info(f"尝试从检查点恢复: {self.last_checkpoint}")
            return True

        return False

    def add_failure_callback(self, callback: Callable[[Dict[str, Any]], None]):
        """
        添加失败回调函数

        Args:
            callback: 回调函数，接收失败信息字典
        """
        self.on_failure_callbacks.append(callback)

    def add_recovery_callback(self, callback: Callable[[Dict[str, Any]], None]):
        """
        添加恢复回调函数

        Args:
            callback: 回调函数，接收恢复信息字典
        """
        self.on_recovery_callbacks.append(callback)



__all__ = ["DistributedTrainingRecoveryMixin"]
