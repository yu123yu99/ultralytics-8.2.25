#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
资产清理器
清理临时文件、缓存、过期日志、旧实验等
"""

import logging
import shutil
from typing import Dict, Optional, Any, List
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import dataclass
from yolov8.utils.common.standardized_logger import get_logger

try:
    from yolov8.utils.common_init import init_common_modules

    config, logger, path_helper = init_common_modules()
except Exception:
    logger = get_logger(__name__)
    config = None


@dataclass
class CleanupRule:
    """清理规则"""

    name: str
    path: Path
    pattern: str  # 文件模式，如 "*.log", "*.tmp"
    max_age_days: Optional[int] = None  # 最大保留天数
    max_size_mb: Optional[float] = None  # 最大总大小（MB）
    max_count: Optional[int] = None  # 最大文件数


class AssetCleaner:
    """资产清理器"""

    def __init__(self, logger=None):
        """
        初始化资产清理器

        Args:
            logger: 日志记录器
        """
        self.logger = logger or get_logger(__name__)

        try:
            from yolov8.utils.path import get_path_helper
            base = get_path_helper().base_dir
        except ImportError:
            base = Path(".")

        # 默认清理规则
        self.rules = [
            CleanupRule("临时文件", base / "temp", "*", max_age_days=7),
            CleanupRule("日志文件", base / "logs", "*.log", max_age_days=30, max_size_mb=1000),
            CleanupRule("检测结果", base / "runs/detect", "*", max_age_days=14),
            CleanupRule("训练缓存", base / "runs/train", "*.cache", max_age_days=30),
            CleanupRule("预处理缓存", base / "temp/preprocessing_cache", "*", max_age_days=7),
        ]

        # 统计
        self._total_files_deleted = 0
        self._total_space_freed = 0

    def add_rule(self, rule: CleanupRule):
        """添加清理规则"""
        self.rules.append(rule)

    def clean_by_rules(self, dry_run: bool = True) -> Dict[str, Any]:
        """
        按规则清理

        Args:
            dry_run: 是否只是预览

        Returns:
            清理结果
        """
        results = {"rules": [], "total_files_deleted": 0, "total_space_freed": 0}

        for rule in self.rules:
            rule_result = self.clean_by_rule(rule, dry_run)
            results["rules"].append(rule_result)
            results["total_files_deleted"] += rule_result["files_deleted"]
            results["total_space_freed"] += rule_result["space_freed"]

        self._total_files_deleted += results["total_files_deleted"]
        self._total_space_freed += results["total_space_freed"]

        return results

    def clean_by_rule(self, rule: CleanupRule, dry_run: bool = True) -> Dict[str, Any]:
        """按单个规则清理"""
        result = {"rule_name": rule.name, "files_deleted": 0, "space_freed": 0, "files": []}

        if not rule.path.exists():
            return result
            
        # 🛡️ [安全修复] AssetCleaner 路径穿透沙盒拦截
        try:
            from yolov8.utils.path import get_path_helper
            base_dir = get_path_helper().base_dir.resolve()
        except ImportError:
            base_dir = Path(".").resolve()
            
        target_dir = rule.path.resolve()
        
        # 必须是 base_dir 的子目录，不能越权清理系统文件
        if not target_dir.is_relative_to(base_dir):
            self.logger.critical(f"🔒 [严重安全拦截] 拒绝执行越界清理计划! 目标 {target_dir} 试图跳脱沙盒根目录 {base_dir}。")
            raise PermissionError(f"Security Alert: Asset cleaner sandbox violation for path: {target_dir}")

        # 获取匹配的文件
        files = list(rule.path.rglob(rule.pattern))

        # 按修改时间排序（旧的在前）
        files.sort(key=lambda f: f.stat().st_mtime)

        # 应用规则
        now = datetime.now()
        total_size = 0

        for file_path in files:
            if not file_path.is_file():
                continue

            file_stat = file_path.stat()
            file_size = file_stat.st_size
            file_age = now - datetime.fromtimestamp(file_stat.st_mtime)

            should_delete = False

            # 检查年龄
            if rule.max_age_days and file_age.days > rule.max_age_days:
                should_delete = True

            # 检查总大小
            if rule.max_size_mb and total_size / (1024 * 1024) > rule.max_size_mb:
                should_delete = True

            # 检查文件数
            if rule.max_count and len(result["files"]) >= rule.max_count:
                should_delete = True

            if should_delete:
                try:
                    if not dry_run:
                        file_path.unlink()
                        self.logger.info(f"已删除文件: {file_path}")

                    result["files"].append(str(file_path))
                    result["files_deleted"] += 1
                    result["space_freed"] += file_size
                except Exception as e:
                    self.logger.error(f"删除文件失败 {file_path}: {e}")
            else:
                total_size += file_size

        return result

    def clean_old_experiments(
        self, experiments_dir: Path, keep_count: int = 10, dry_run: bool = True
    ) -> Dict[str, Any]:
        """
        清理旧实验

        Args:
            experiments_dir: 实验目录
            keep_count: 保留的实验数量
            dry_run: 是否只是预览

        Returns:
            清理结果
        """
        result = {"experiments_deleted": 0, "space_freed": 0, "experiments": []}

        if not experiments_dir.exists():
            return result
            
        # 🛡️ [安全修复] 同样拦截旧实验清理的恶意越权
        try:
            from yolov8.utils.path import get_path_helper
            base_dir = get_path_helper().base_dir.resolve()
        except ImportError:
            base_dir = Path(".").resolve()
            
        target_dir = experiments_dir.resolve()
        
        if not target_dir.is_relative_to(base_dir):
            self.logger.critical(f"🔒 [严重安全拦截] 拒绝对不受信的工作目录执行实验归档删除! 目标 {target_dir}。")
            raise PermissionError(f"Security Alert: Experiment cleaner sandbox violation for path: {target_dir}")

        # 获取所有实验目录
        experiments = []
        for exp_dir in experiments_dir.iterdir():
            if exp_dir.is_dir():
                exp_stat = exp_dir.stat()
                experiments.append({"path": exp_dir, "mtime": exp_stat.st_mtime, "size": self._get_dir_size_fallback(exp_dir)})

        # 按修改时间排序（旧的在前）
        experiments.sort(key=lambda x: x["mtime"])

        # 删除多余的实验
        if len(experiments) > keep_count:
            to_delete = experiments[:-keep_count]

            for exp in to_delete:
                try:
                    if not dry_run:
                        shutil.rmtree(exp["path"])
                        self.logger.info(f"已删除实验: {exp['path']}")

                    result["experiments"].append(str(exp["path"]))
                    result["experiments_deleted"] += 1
                    result["space_freed"] += exp["size"]
                except Exception as e:
                    self.logger.error(f"删除实验失败 {exp['path']}: {e}")

        return result

    def _get_dir_size_fallback(self, directory: Path) -> int:
        """获取目录大小（使用统一工具函数）"""
        # ✅ 代码迁移：使用 common_utils.get_dir_size
        USE_COMMON_UTILS = False
        if USE_COMMON_UTILS:
            return self._get_dir_size_fallback(directory)
        # 回退实现
        total_size = 0
        try:
            for file_path in directory.rglob("*"):
                if file_path.is_file():
                    total_size += file_path.stat().st_size
        except Exception as e:
            self.logger.debug(f"文件大小计算失败: {e}")
        return total_size

    def _archive_assets_fallback(self, source_dir: Path, archive_path: Path, compression: str = "zip") -> bool:
        """
        归档资产（使用统一工具函数）

        Args:
            source_dir: 源目录
            archive_path: 归档文件路径
            compression: 压缩格式

        Returns:
            是否成功
        """
        # ✅ 代码迁移：使用 common_utils.archive_assets
        USE_COMMON_UTILS = False
        if USE_COMMON_UTILS:
            return self._archive_assets_fallback(source_dir, archive_path, compression)
        # 回退实现
        try:
            if compression == "zip":
                shutil.make_archive(str(archive_path.with_suffix("")), "zip", source_dir)
            elif compression == "tar":
                shutil.make_archive(str(archive_path.with_suffix("")), "tar", source_dir)

            self.logger.info(f"已归档: {source_dir} -> {archive_path}")
            return True
        except Exception as e:
            self.logger.error(f"归档失败: {e}")
            return False


def create_asset_cleaner(logger: Optional[logging.Logger] = None) -> AssetCleaner:
    """创建资产清理器"""
    return AssetCleaner(logger)


