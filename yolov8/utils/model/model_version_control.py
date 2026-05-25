#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型版本控制系统
提供Git-like的版本控制功能：分支、合并、回滚、版本对比
"""

import time
import logging
import shutil
import hashlib
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from dataclasses import dataclass, field, asdict
from enum import Enum
from datetime import datetime
import json

# ✅ 统一错误处理导入
try:
    from yolov8.utils.common.error_management import handle_file_errors, handle_model_errors
except ImportError:

    def handle_file_errors(func):
        return func

    def handle_model_errors(func):
        return func


class VersionStatus(Enum):
    """版本状态"""

    STABLE = "stable"
    BETA = "beta"
    ALPHA = "alpha"
    DEPRECATED = "deprecated"


@dataclass
class ModelVersion:
    """模型版本"""

    version_id: str
    branch: str
    commit_hash: str
    model_path: str
    parent_version: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    author: str = "system"
    message: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    status: VersionStatus = VersionStatus.ALPHA
    tags: List[str] = field(default_factory=list)


@dataclass
class VersionDiff:
    """版本差异"""

    from_version: str
    to_version: str
    file_changed: bool = False
    metadata_changed: bool = False
    performance_diff: Optional[Dict[str, float]] = None
    size_diff: Optional[int] = None


class ModelVersionControl:
    """
    模型版本控制器
    提供Git-like的版本控制功能
    """

    def __init__(self, repository_path: str = "runs/model_repository", logger: Optional[logging.Logger] = None):
        """
        初始化版本控制器

        Args:
            repository_path: 仓库路径
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        self.repository_path = Path(repository_path)
        self.repository_path.mkdir(parents=True, exist_ok=True)

        # 版本存储
        self.versions_dir = self.repository_path / "versions"
        self.versions_dir.mkdir(exist_ok=True)

        # 分支存储
        self.branches_dir = self.repository_path / "branches"
        self.branches_dir.mkdir(exist_ok=True)

        # 元数据文件
        self.metadata_file = self.repository_path / "versions.json"

        # 版本字典 {version_id: ModelVersion}
        self.versions: Dict[str, ModelVersion] = {}

        # 当前分支
        self.current_branch = "main"

        # 当前版本
        self.current_version: Optional[str] = None

        # 加载元数据
        self._load_metadata()

        # 统计信息
        self._total_commits = 0
        self._total_branches = 0
        self._total_merges = 0

    @handle_file_errors
    def _load_metadata(self):
        """加载版本元数据"""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, "r", encoding="utf-8") as f:
                    data = json.load(f)

                    # 加载版本
                    for version_data in data.get("versions", []):
                        version = ModelVersion(**version_data)
                        self.versions[version.version_id] = version

                    # 加载当前分支和版本
                    self.current_branch = data.get("current_branch", "main")
                    self.current_version = data.get("current_version")

                self.logger.info(f"已加载{len(self.versions)}个版本")
            except Exception as e:
                self.logger.error(f"加载版本元数据失败: {e}")

    @handle_file_errors
    def _save_metadata(self):
        """保存版本元数据"""
        try:
            data = {
                "versions": [asdict(v) for v in self.versions.values()],
                "current_branch": self.current_branch,
                "current_version": self.current_version,
                "last_updated": time.time(),
            }

            with open(self.metadata_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.logger.error(f"保存版本元数据失败: {e}")

    @handle_file_errors
    def _calculate_hash(self, file_path: Path) -> str:
        """计算文件哈希"""
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()[:16]

    @handle_file_errors
    def commit(
        self,
        model_path: str,
        branch: Optional[str] = None,
        message: str = "",
        author: str = "system",
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[List[str]] = None,
    ) -> str:
        """
        提交新版本

        Args:
            model_path: 模型文件路径
            branch: 分支名称（None使用当前分支）
            message: 提交消息
            author: 作者
            metadata: 元数据
            tags: 标签列表

        Returns:
            版本ID
        """
        branch = branch or self.current_branch

        # 读取模型文件
        model_file = Path(model_path)
        if not model_file.exists():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        # 计算哈希
        commit_hash = self._calculate_hash(model_file)

        # 生成版本ID
        version_id = f"{branch}_{int(time.time())}_{commit_hash[:8]}"

        # 获取父版本
        parent_version = self.current_version

        # 复制模型文件到版本目录
        version_dir = self.versions_dir / version_id
        version_dir.mkdir(exist_ok=True)
        version_model_path = version_dir / model_file.name
        shutil.copy2(model_file, version_model_path)

        # 创建版本对象
        version = ModelVersion(
            version_id=version_id,
            branch=branch,
            commit_hash=commit_hash,
            model_path=str(version_model_path),
            parent_version=parent_version,
            author=author,
            message=message,
            metadata=metadata or {},
            tags=tags or [],
        )

        # 保存版本
        self.versions[version_id] = version
        self.current_version = version_id

        # 更新分支指针
        branch_file = self.branches_dir / branch
        branch_file.write_text(version_id)

        self._save_metadata()
        self._total_commits += 1

        self.logger.info(f"版本已提交: {version_id} (分支: {branch})")

        return version_id

    @handle_file_errors
    def create_branch(self, branch_name: str, from_version: Optional[str] = None) -> bool:
        """
        创建新分支

        Args:
            branch_name: 分支名称
            from_version: 起始版本（None使用当前版本）

        Returns:
            是否成功创建
        """
        if branch_name in self._list_branches():
            self.logger.warning(f"分支已存在: {branch_name}")
            return False

        from_version = from_version or self.current_version
        if not from_version:
            self.logger.error("没有可用的起始版本")
            return False

        # 创建分支指针
        branch_file = self.branches_dir / branch_name
        branch_file.write_text(from_version)

        self._total_branches += 1
        self.logger.info(f"分支已创建: {branch_name} (从版本: {from_version})")

        return True

    def checkout(self, branch_or_version: str) -> bool:
        """
        切换到指定分支或版本

        Args:
            branch_or_version: 分支名称或版本ID

        Returns:
            是否成功切换
        """
        # 检查是否是分支
        branch_file = self.branches_dir / branch_or_version
        if branch_file.exists():
            version_id = branch_file.read_text().strip()
            self.current_branch = branch_or_version
            self.current_version = version_id
            self._save_metadata()
            self.logger.info(f"已切换到分支: {branch_or_version} (版本: {version_id})")
            return True

        # 检查是否是版本ID
        if branch_or_version in self.versions:
            version = self.versions[branch_or_version]
            self.current_branch = version.branch
            self.current_version = branch_or_version
            self._save_metadata()
            self.logger.info(f"已切换到版本: {branch_or_version}")
            return True

        self.logger.error(f"分支或版本不存在: {branch_or_version}")
        return False

    def merge(self, source_branch: str, target_branch: Optional[str] = None, message: str = "") -> Optional[str]:
        """
        合并分支

        Args:
            source_branch: 源分支
            target_branch: 目标分支（None使用当前分支）
            message: 合并消息

        Returns:
            合并后的版本ID
        """
        target_branch = target_branch or self.current_branch

        # 获取源分支的最新版本
        source_branch_file = self.branches_dir / source_branch
        if not source_branch_file.exists():
            self.logger.error(f"源分支不存在: {source_branch}")
            return None

        source_version_id = source_branch_file.read_text().strip()
        source_version = self.versions.get(source_version_id)

        if not source_version:
            self.logger.error(f"源版本不存在: {source_version_id}")
            return None

        # 获取目标分支的最新版本
        target_branch_file = self.branches_dir / target_branch
        if not target_branch_file.exists():
            self.logger.error(f"目标分支不存在: {target_branch}")
            return None

        target_version_id = target_branch_file.read_text().strip()

        # 复制源版本的模型文件
        source_model_path = Path(source_version.model_path)
        if not source_model_path.exists():
            self.logger.error(f"源模型文件不存在: {source_model_path}")
            return None

        # 创建合并版本
        merge_message = f"Merge {source_branch} into {target_branch}" + (f": {message}" if message else "")

        # 切换到目标分支
        self.checkout(target_branch)

        # 提交合并版本
        merged_version_id = self.commit(
            model_path=str(source_model_path),
            branch=target_branch,
            message=merge_message,
            metadata={
                "merge_from": source_branch,
                "merge_from_version": source_version_id,
                "merge_to": target_branch,
                "merge_to_version": target_version_id,
            },
        )

        self._total_merges += 1
        self.logger.info(f"分支已合并: {source_branch} -> {target_branch} (版本: {merged_version_id})")

        return merged_version_id

    def diff(self, version1: str, version2: str) -> VersionDiff:
        """
        比较两个版本的差异

        Args:
            version1: 版本1 ID
            version2: 版本2 ID

        Returns:
            版本差异
        """
        v1 = self.versions.get(version1)
        v2 = self.versions.get(version2)

        if not v1 or not v2:
            raise ValueError(f"版本不存在: {version1} 或 {version2}")

        diff = VersionDiff(from_version=version1, to_version=version2)

        # 检查文件是否改变
        if v1.commit_hash != v2.commit_hash:
            diff.file_changed = True

            # 计算文件大小差异
            path1 = Path(v1.model_path)
            path2 = Path(v2.model_path)
            if path1.exists() and path2.exists():
                size1 = path1.stat().st_size
                size2 = path2.stat().st_size
                diff.size_diff = size2 - size1

        # 检查元数据是否改变
        if v1.metadata != v2.metadata:
            diff.metadata_changed = True

        # 检查性能差异（如果元数据中有）
        if "performance" in v1.metadata and "performance" in v2.metadata:
            perf1 = v1.metadata["performance"]
            perf2 = v2.metadata["performance"]
            diff.performance_diff = {}
            for key in set(perf1.keys()) | set(perf2.keys()):
                val1 = perf1.get(key, 0)
                val2 = perf2.get(key, 0)
                diff.performance_diff[key] = val2 - val1

        return diff

    def tag_version(self, version_id: str, tag: str) -> bool:
        """
        为版本打标签

        Args:
            version_id: 版本ID
            tag: 标签名称

        Returns:
            是否成功
        """
        if version_id not in self.versions:
            self.logger.error(f"版本不存在: {version_id}")
            return False

        version = self.versions[version_id]
        if tag not in version.tags:
            version.tags.append(tag)
            self._save_metadata()
            self.logger.info(f"版本已打标签: {version_id} -> {tag}")

        return True

    def list_versions(self, branch: Optional[str] = None, status: Optional[VersionStatus] = None) -> List[ModelVersion]:
        """
        列出版本

        Args:
            branch: 分支名称（None列出所有）
            status: 状态过滤（None不过滤）

        Returns:
            版本列表
        """
        versions = list(self.versions.values())

        if branch:
            versions = [v for v in versions if v.branch == branch]

        if status:
            versions = [v for v in versions if v.status == status]

        # 按创建时间排序
        versions.sort(key=lambda v: v.created_at, reverse=True)

        return versions

    def _list_branches(self) -> List[str]:
        """列出所有分支"""
        return [f.name for f in self.branches_dir.iterdir() if f.is_file()]

    def list_branches(self) -> List[str]:
        """列出所有分支"""
        return self._list_branches()

    def get_version(self, version_id: str) -> Optional[ModelVersion]:
        """获取版本信息"""
        return self.versions.get(version_id)

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "total_commits": self._total_commits,
            "total_branches": len(self._list_branches()),
            "total_merges": self._total_merges,
            "total_versions": len(self.versions),
            "current_branch": self.current_branch,
            "current_version": self.current_version,
        }


def create_version_control(
    repository_path: str = "runs/model_repository", logger: Optional[logging.Logger] = None
) -> ModelVersionControl:
    """创建版本控制器实例"""
    return ModelVersionControl(repository_path=repository_path, logger=logger)
