#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练检查点管理模块
自动管理训练检查点：清理、压缩、验证、恢复
"""

import os
import shutil
import gzip
import pickle
import json
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple, Union
from datetime import datetime
import hashlib

# ✅ 统一错误处理导入
try:
    from yolov8.utils.common.error_management import handle_file_errors, handle_model_errors
except ImportError:

    def handle_file_errors(func):
        return func

    def handle_model_errors(func):
        return func


class CheckpointManager:
    """
    检查点管理器
    管理训练检查点的保存、清理、验证和恢复
    """

    def __init__(
        self,
        checkpoint_dir: str,
        keep_last_n: int = 5,
        keep_best: bool = True,
        compress_old: bool = True,
        verify_integrity: bool = True,
        logger: Optional[logging.Logger] = None,
    ):
        """
        初始化检查点管理器

        Args:
            checkpoint_dir: 检查点目录
            keep_last_n: 保留最近N个检查点
            keep_best: 是否始终保留最佳检查点
            compress_old: 是否压缩旧检查点
            verify_integrity: 是否验证检查点完整性
            logger: 日志记录器
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.keep_last_n = keep_last_n
        self.keep_best = keep_best
        self.compress_old = compress_old
        self.verify_integrity = verify_integrity
        self.logger = logger or logging.getLogger(__name__)

        self.metadata_file = self.checkpoint_dir / "checkpoints_metadata.json"
        self.metadata = self._load_metadata()

        # ✅ 新增：操作统计
        self._total_saves = 0
        self._total_deletes = 0
        self._total_compressions = 0
        self._total_validations = 0
        self._validation_failures = 0

    @handle_file_errors
    def _load_metadata(self) -> Dict[str, Any]:
        """加载检查点元数据"""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                self.logger.warning(f"加载检查点元数据失败: {e}")
        return {"checkpoints": [], "best_checkpoint": None}

    @handle_file_errors
    def _save_metadata(self):
        """保存检查点元数据"""
        try:
            with open(self.metadata_file, "w", encoding="utf-8") as f:
                json.dump(self.metadata, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.logger.error(f"保存检查点元数据失败: {e}")

    def _get_checkpoint_info(self, checkpoint_path: Path) -> Dict[str, Any]:
        """
        获取检查点信息

        Args:
            checkpoint_path: 检查点路径

        Returns:
            检查点信息字典
        """
        try:
            import torch

            from yolov8.utils.security import safe_torch_load
            checkpoint = safe_torch_load(checkpoint_path, map_location="cpu")

            info = {
                "path": str(checkpoint_path),
                "size": checkpoint_path.stat().st_size,
                "modified_time": checkpoint_path.stat().st_mtime,
                "epoch": checkpoint.get("epoch", -1),
                "best_fitness": checkpoint.get("best_fitness", 0.0),
                "fitness": checkpoint.get("fitness", 0.0),
                "model_hash": self._compute_file_hash(checkpoint_path),
            }

            # 提取更多信息
            if "metrics" in checkpoint:
                info["metrics"] = checkpoint["metrics"]

            return info
        except Exception as e:
            self.logger.error(f"读取检查点信息失败 {checkpoint_path}: {e}")
            return {
                "path": str(checkpoint_path),
                "size": checkpoint_path.stat().st_size if checkpoint_path.exists() else 0,
                "modified_time": checkpoint_path.stat().st_mtime if checkpoint_path.exists() else 0,
                "error": str(e),
            }

    def _compute_file_hash(self, file_path: Path) -> str:
        """计算文件哈希值"""
        try:
            hash_md5 = hashlib.md5()
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_md5.update(chunk)
            return hash_md5.hexdigest()
        except Exception as e:
            self.logger.warning(f"计算文件哈希失败: {e}")
            return ""

    def _verify_checkpoint(self, checkpoint_path: Path) -> Tuple[bool, str]:
        """
        验证检查点完整性（增强版：添加更详细的检查）

        Args:
            checkpoint_path: 检查点路径

        Returns:
            (是否有效, 错误消息)
        """
        if not checkpoint_path.exists():
            return False, "检查点文件不存在"

        # ✅ 增强：检查文件大小
        file_size = checkpoint_path.stat().st_size
        if file_size == 0:
            return False, "检查点文件为空"
        if file_size < 1024:  # 小于1KB可能有问题
            return False, f"检查点文件异常小 ({file_size} 字节)"

        try:
            import torch

            # ✅ 增强：使用weights_only=False以支持完整checkpoint，但添加警告
            try:
                from yolov8.utils.security import safe_torch_load
                checkpoint = safe_torch_load(checkpoint_path, map_location="cpu", weights_only=False)
            except TypeError:
                # 旧版本PyTorch不支持weights_only参数
                checkpoint = safe_torch_load(checkpoint_path, map_location="cpu")

            # ✅ 增强：检查必需字段（更全面）
            required_fields = ["epoch", "model"]
            missing_fields = []
            for field in required_fields:
                if field not in checkpoint:
                    missing_fields.append(field)

            if missing_fields:
                return False, f"缺少必需字段: {', '.join(missing_fields)}"

            # ✅ 增强：检查模型权重格式和内容
            if not isinstance(checkpoint["model"], dict):
                return False, "模型权重格式无效（应为字典）"

            # ✅ 增强：检查权重字典是否为空
            if len(checkpoint["model"]) == 0:
                return False, "模型权重字典为空"

            # ✅ 增强：检查epoch值是否合理
            if "epoch" in checkpoint:
                epoch = checkpoint["epoch"]
                if not isinstance(epoch, (int, float)) or epoch < 0:
                    return False, f"epoch值无效: {epoch}"

            return True, ""

        except Exception as e:
            return False, f"检查点验证失败: {e}"

    @handle_file_errors
    def register_checkpoint(self, checkpoint_path: Union[str, Path], is_best: bool = False) -> bool:
        """
        注册检查点

        Args:
            checkpoint_path: 检查点路径
            is_best: 是否为最佳检查点

        Returns:
            是否成功
        """
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            self.logger.error(f"检查点不存在: {checkpoint_path}")
            return False

        # 验证检查点
        if self.verify_integrity:
            self._total_validations += 1
            is_valid, error = self._verify_checkpoint(checkpoint_path)
            if not is_valid:
                self._validation_failures += 1
                self.logger.error(f"检查点验证失败: {error}")
                return False

        # 获取检查点信息
        info = self._get_checkpoint_info(checkpoint_path)
        info["registered_at"] = datetime.now().isoformat()
        info["is_best"] = is_best

        # 添加到元数据
        if "checkpoints" not in self.metadata:
            self.metadata["checkpoints"] = []

        # 检查是否已存在
        existing_idx = None
        for idx, cp in enumerate(self.metadata["checkpoints"]):
            if cp.get("path") == str(checkpoint_path):
                existing_idx = idx
                break

        if existing_idx is not None:
            self.metadata["checkpoints"][existing_idx] = info
        else:
            self.metadata["checkpoints"].append(info)

        # 更新最佳检查点
        if is_best:
            self.metadata["best_checkpoint"] = str(checkpoint_path)

        # 按修改时间排序
        self.metadata["checkpoints"].sort(key=lambda x: x.get("modified_time", 0), reverse=True)

        self._save_metadata()
        self._total_saves += 1
        self.logger.info(f"已注册检查点: {checkpoint_path.name}")

        # 自动清理
        self.cleanup_old_checkpoints()

        return True

    @handle_file_errors
    def cleanup_old_checkpoints(self):
        """清理旧检查点"""
        if "checkpoints" not in self.metadata or not self.metadata["checkpoints"]:
            return

        checkpoints = self.metadata["checkpoints"]

        # 确定要保留的检查点
        keep_paths = set()

        # 保留最新的N个
        for cp in checkpoints[: self.keep_last_n]:
            keep_paths.add(cp["path"])

        # 保留最佳检查点
        if self.keep_best and self.metadata.get("best_checkpoint"):
            keep_paths.add(self.metadata["best_checkpoint"])

        # 清理不在保留列表中的检查点
        removed_count = 0
        for cp in checkpoints:
            cp_path = Path(cp["path"])
            if cp_path.exists() and str(cp_path) not in keep_paths:
                try:
                    # 压缩而不是删除
                    if self.compress_old:
                        compressed_path = cp_path.with_suffix(cp_path.suffix + ".gz")
                        if not compressed_path.exists():
                            with open(cp_path, "rb") as f_in:
                                with gzip.open(compressed_path, "wb") as f_out:
                                    shutil.copyfileobj(f_in, f_out)
                            self._total_compressions += 1
                            self.logger.info(f"已压缩检查点: {cp_path.name}")

                    # 删除原文件
                    cp_path.unlink()
                    self._total_deletes += 1
                    removed_count += 1
                except Exception as e:
                    self.logger.warning(f"清理检查点失败 {cp_path}: {e}")

        # 更新元数据
        self.metadata["checkpoints"] = [
            cp for cp in checkpoints if Path(cp["path"]).exists() or str(cp["path"]) in keep_paths
        ]
        self._save_metadata()

        if removed_count > 0:
            self.logger.info(f"已清理 {removed_count} 个旧检查点")

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取检查点管理统计信息（增强版：新增功能）

        Returns:
            统计字典
        """
        stats = {
            "total_saves": self._total_saves,
            "total_deletes": self._total_deletes,
            "total_compressions": self._total_compressions,
            "total_validations": self._total_validations,
            "validation_failures": self._validation_failures,
            "validation_success_rate": (
                (self._total_validations - self._validation_failures) / self._total_validations
                if self._total_validations > 0
                else 0.0
            ),
            "checkpoints_count": len(self.metadata.get("checkpoints", [])),
            "has_best_checkpoint": self.metadata.get("best_checkpoint") is not None,
        }
        return stats

    def get_best_checkpoint(self) -> Optional[Path]:
        """获取最佳检查点路径"""
        best_path = self.metadata.get("best_checkpoint")
        if best_path and Path(best_path).exists():
            return Path(best_path)
        return None

    def get_latest_checkpoint(self) -> Optional[Path]:
        """获取最新检查点路径"""
        if "checkpoints" not in self.metadata or not self.metadata["checkpoints"]:
            return None

        checkpoints = self.metadata["checkpoints"]
        if checkpoints:
            latest_path = Path(checkpoints[0]["path"])
            if latest_path.exists():
                return latest_path
        return None

    def auto_resume_best(self, model_path: Optional[str] = None) -> Optional[str]:
        """
        ✅ 新增：自动恢复最佳检查点

        Args:
            model_path: 如果提供，将检查点复制到此路径；否则返回检查点路径

        Returns:
            恢复的检查点路径，如果失败则返回None
        """
        best_checkpoint = self.get_best_checkpoint()
        if not best_checkpoint:
            self.logger.info("未找到最佳检查点，将从头开始训练")
            return None

        # 验证检查点完整性
        if self.verify_integrity:
            is_valid, error = self._verify_checkpoint(best_checkpoint)
            if not is_valid:
                self.logger.warning(f"最佳检查点验证失败: {error}，将从头开始训练")
                return None

        if model_path:
            # 复制检查点到指定路径
            try:
                import shutil

                shutil.copy2(best_checkpoint, model_path)
                self.logger.info(f"✓ 已自动恢复最佳检查点: {best_checkpoint.name} -> {model_path}")
                return model_path
            except Exception as e:
                self.logger.error(f"复制最佳检查点失败: {e}")
                return None
        else:
            # 直接返回检查点路径
            self.logger.info(f"✓ 找到最佳检查点: {best_checkpoint}")
            return str(best_checkpoint)

    def list_checkpoints(self) -> List[Dict[str, Any]]:
        """列出所有检查点"""
        if "checkpoints" not in self.metadata:
            return []

        # 过滤存在的检查点
        existing = []
        for cp in self.metadata["checkpoints"]:
            cp_path = Path(cp["path"])
            if cp_path.exists():
                existing.append(cp)
            else:
                # 检查压缩版本
                compressed_path = cp_path.with_suffix(cp_path.suffix + ".gz")
                if compressed_path.exists():
                    cp["compressed"] = True
                    cp["path"] = str(compressed_path)
                    existing.append(cp)

        return existing

    @handle_model_errors
    def restore_checkpoint(self, checkpoint_path: Optional[Union[str, Path]] = None) -> Optional[Path]:
        """
        恢复检查点（解压如果需要）

        Args:
            checkpoint_path: 检查点路径（None则使用最新）

        Returns:
            恢复后的检查点路径
        """
        if checkpoint_path is None:
            checkpoint_path = self.get_latest_checkpoint()
        else:
            checkpoint_path = Path(checkpoint_path)

        if checkpoint_path is None or not checkpoint_path.exists():
            self.logger.error("没有可用的检查点")
            return None

        # 如果是压缩文件，先解压
        if checkpoint_path.suffix == ".gz":
            uncompressed_path = checkpoint_path.with_suffix("")
            if not uncompressed_path.exists():
                try:
                    with gzip.open(checkpoint_path, "rb") as f_in:
                        with open(uncompressed_path, "wb") as f_out:
                            shutil.copyfileobj(f_in, f_out)
                    self.logger.info(f"已解压检查点: {uncompressed_path.name}")
                except Exception as e:
                    self.logger.error(f"解压检查点失败: {e}")
                    return None
            return uncompressed_path

        return checkpoint_path


def create_checkpoint_manager(
    checkpoint_dir: str,
    keep_last_n: int = 5,
    keep_best: bool = True,
    compress_old: bool = True,
    verify_integrity: bool = True,
    logger: Optional[logging.Logger] = None,
) -> CheckpointManager:
    """
    创建检查点管理器实例

    Args:
        checkpoint_dir: 检查点目录
        keep_last_n: 保留最近N个检查点
        keep_best: 是否始终保留最佳检查点
        compress_old: 是否压缩旧检查点
        verify_integrity: 是否验证检查点完整性
        logger: 日志记录器

    Returns:
        CheckpointManager实例
    """
    return CheckpointManager(
        checkpoint_dir=checkpoint_dir,
        keep_last_n=keep_last_n,
        keep_best=keep_best,
        compress_old=compress_old,
        verify_integrity=verify_integrity,
        logger=logger,
    )
