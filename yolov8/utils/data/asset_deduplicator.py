#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
资产去重器
检测和清理重复的模型文件和数据文件
"""

import hashlib
import logging
from typing import Dict, Optional, Any, List, Tuple
from pathlib import Path
from dataclasses import dataclass
from collections import defaultdict

from yolov8.utils.data.image_extensions import get_configured_image_extensions

try:
    from utils.common_init import init_common_modules

    config, logger, path_helper = init_common_modules()
except Exception:
    logger = logging.getLogger(__name__)
    config = None


@dataclass
class DuplicateGroup:
    """重复文件组"""

    file_hash: str
    files: List[Path]
    total_size: int
    keep_file: Optional[Path] = None  # 保留的文件


class AssetDeduplicator:
    """资产去重器"""

    def __init__(self, logger: Optional[logging.Logger] = None, chunk_size: int = 8192):
        """
        初始化资产去重器

        Args:
            logger: 日志记录器
            chunk_size: 读取文件块大小
        """
        self.logger = logger or logging.getLogger(__name__)
        self.chunk_size = chunk_size

        # 统计
        self._total_files_scanned = 0
        self._total_duplicates_found = 0
        self._total_space_saved = 0

    def calculate_file_hash(self, file_path: Path) -> str:
        """计算文件哈希值"""
        sha256 = hashlib.sha256()

        try:
            with open(file_path, "rb") as f:
                while chunk := f.read(self.chunk_size):
                    sha256.update(chunk)
            return sha256.hexdigest()
        except Exception as e:
            self.logger.error(f"计算文件哈希失败 {file_path}: {e}")
            return ""

    def find_duplicates(
        self, directories: List[Path], file_extensions: Optional[List[str]] = None
    ) -> List[DuplicateGroup]:
        """
        查找重复文件

        Args:
            directories: 要扫描的目录列表
            file_extensions: 文件扩展名列表（None表示所有文件）

        Returns:
            重复文件组列表
        """
        if file_extensions is None:
            file_extensions = [".pt", ".onnx", ".engine", ".pth"]
        normalized_extensions = {
            extension if extension.startswith(".") else f".{extension}"
            for extension in (str(value).strip().lower() for value in file_extensions)
            if extension
        } if file_extensions else None

        # 按哈希值分组文件
        hash_to_files: Dict[str, List[Path]] = defaultdict(list)

        # 扫描文件
        for directory in directories:
            if not directory.exists():
                continue

            for file_path in directory.rglob("*"):
                if file_path.is_file():
                    if normalized_extensions is not None and file_path.suffix.lower() not in normalized_extensions:
                        continue

                    self._total_files_scanned += 1
                    file_hash = self.calculate_file_hash(file_path)

                    if file_hash:
                        hash_to_files[file_hash].append(file_path)

        # 找出重复文件组
        duplicate_groups = []
        for file_hash, files in hash_to_files.items():
            if len(files) > 1:
                total_size = sum(f.stat().st_size for f in files)

                # 选择保留的文件（通常保留最新的）
                keep_file = max(files, key=lambda f: f.stat().st_mtime)

                duplicate_group = DuplicateGroup(
                    file_hash=file_hash, files=files, total_size=total_size, keep_file=keep_file
                )
                duplicate_groups.append(duplicate_group)

                self._total_duplicates_found += len(files) - 1
                self._total_space_saved += total_size - keep_file.stat().st_size

        return duplicate_groups

    def find_model_duplicates(self, model_dirs: Optional[List[Path]] = None) -> List[DuplicateGroup]:
        """查找模型重复文件"""
        if model_dirs is None:
            try:
                from yolov8.utils.path import get_path_helper
                base = get_path_helper().base_dir
            except ImportError:
                base = Path(".")
            model_dirs = [base / "models", base / "ptfiles", base / "weights", base / "runs/train"]

        return self.find_duplicates(model_dirs, [".pt", ".onnx", ".engine", ".pth"])

    def find_data_duplicates(self, data_dirs: Optional[List[Path]] = None) -> List[DuplicateGroup]:
        """查找数据重复文件"""
        if data_dirs is None:
            try:
                from yolov8.utils.path import get_path_helper
                base = get_path_helper().base_dir
            except ImportError:
                base = Path(".")
            data_dirs = [base / "data/images", base / "data/JPEGImages"]

        return self.find_duplicates(data_dirs, list(get_configured_image_extensions()))

    def remove_duplicates(self, duplicate_groups: List[DuplicateGroup], dry_run: bool = True) -> Tuple[int, int]:
        """
        删除重复文件

        Args:
            duplicate_groups: 重复文件组列表
            dry_run: 是否只是预览（不实际删除）

        Returns:
            (删除的文件数, 释放的空间)
        """
        deleted_count = 0
        freed_space = 0

        for group in duplicate_groups:
            for file_path in group.files:
                if file_path == group.keep_file:
                    continue

                try:
                    file_size = file_path.stat().st_size

                    if not dry_run:
                        file_path.unlink()
                        self.logger.info(f"已删除重复文件: {file_path}")

                    deleted_count += 1
                    freed_space += file_size
                except Exception as e:
                    self.logger.error(f"删除文件失败 {file_path}: {e}")

        return deleted_count, freed_space

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "total_files_scanned": self._total_files_scanned,
            "total_duplicates_found": self._total_duplicates_found,
            "total_space_saved": self._total_space_saved,
            "total_space_saved_mb": self._total_space_saved / (1024 * 1024),
        }


def create_asset_deduplicator(logger: Optional[logging.Logger] = None, chunk_size: int = 8192) -> AssetDeduplicator:
    """创建资产去重器"""
    return AssetDeduplicator(logger, chunk_size)
