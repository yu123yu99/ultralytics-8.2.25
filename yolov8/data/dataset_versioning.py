#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集版本管理模块
提供数据集快照、版本记录、变更追踪和回滚功能
"""

import os
import shutil
import json
import hashlib
import logging
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict, field

from yolov8.utils.data.image_extensions import iter_image_files


@dataclass
class DatasetVersion:
    """数据集版本信息"""
    version_id: str
    name: str
    description: str
    created_at: str
    images_count: int
    labels_count: int
    classes: List[str]
    train_count: int
    val_count: int
    test_count: int
    dataset_hash: str
    snapshot_path: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class DatasetVersionManager:
    """
    数据集版本管理器
    管理数据集版本、快照和回滚
    """
    
    def __init__(
        self,
        datasets_dir: Optional[str] = None,
        versions_dir: Optional[str] = None,
        logger: Optional[logging.Logger] = None
    ):
        """
        初始化版本管理器
        
        Args:
            datasets_dir: 数据集根目录（None则使用默认路径）
            versions_dir: 版本存储目录（None则使用默认路径）
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        
        # 确定目录
        from yolov8.utils.common.env_config import get_config_manager
        cfg = get_config_manager()
        if datasets_dir is None:
            datasets_dir = cfg.get("paths.data", "data")
        if versions_dir is None:
            versions_dir = cfg.get("paths.dataset_versions", "data/versions")
        
        self.datasets_dir = Path(datasets_dir)
        self.versions_dir = Path(versions_dir)
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        
        self.metadata_file = self.versions_dir / 'versions_metadata.json'
        self.versions: Dict[str, DatasetVersion] = {}
        
        # 统计信息
        self._total_versions_created = 0
        self._total_rollbacks = 0
        self._total_snapshots = 0
        
        self._load_metadata()
    
    def _load_metadata(self):
        """加载版本元数据"""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    for version_data in data.get('versions', []):
                        version = DatasetVersion(**version_data)
                        self.versions[version.version_id] = version
                self.logger.info(f"已加载 {len(self.versions)} 个数据集版本")
            except Exception as e:
                self.logger.warning(f"加载版本元数据失败: {e}")
    
    def _save_metadata(self):
        """保存版本元数据"""
        try:
            data = {
                'versions': [asdict(v) for v in self.versions.values()],
                'total_versions': len(self.versions),
                'last_updated': datetime.now().isoformat()
            }
            with open(self.metadata_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.logger.error(f"保存版本元数据失败: {e}")
    
    def _calculate_dataset_hash(
        self,
        images_dir: str,
        labels_dir: str,
        classes_file: Optional[str] = None,
    ) -> str:
        """
        计算数据集哈希值
        
        Args:
            images_dir: 图像目录
            labels_dir: 标签目录
            classes_file: 类别文件
            
        Returns:
            数据集哈希值
        """
        hasher = hashlib.md5()
        
        images_root = Path(images_dir)
        if images_root.exists():
            for file_path in iter_image_files(images_root, recursive=True):
                hasher.update(file_path.relative_to(images_root).as_posix().encode("utf-8", errors="ignore"))
                with open(file_path, "rb") as f:
                    for chunk in iter(lambda: f.read(1024 * 1024), b""):
                        hasher.update(chunk)

        labels_root = Path(labels_dir)
        if labels_root.exists():
            for file_path in self._iter_label_files(str(labels_root)):
                hasher.update(file_path.relative_to(labels_root).as_posix().encode("utf-8", errors="ignore"))
                with open(file_path, "rb") as f:
                    for chunk in iter(lambda: f.read(1024 * 1024), b""):
                        hasher.update(chunk)

        classes_path = Path(classes_file) if classes_file else None
        if classes_path and classes_path.is_file():
            hasher.update(b"classes_file")
            with open(classes_path, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    hasher.update(chunk)

        return hasher.hexdigest()
    
    def _count_files(self, directory: str, extension: str = '*') -> int:
        """统计文件数量"""
        dir_path = Path(directory)
        if not dir_path.exists():
            return 0
        
        if extension == '*':
            return len(list(dir_path.glob('*')))
        else:
            return len(list(dir_path.glob(f'*.{extension}')))

    def _count_image_files(self, directory: str, recursive: bool = False) -> int:
        """Count files recognized by the shared image-extension configuration."""
        return len(iter_image_files(directory, recursive=recursive))

    def _count_label_files(self, directory: str, recursive: bool = False) -> int:
        """Count YOLO label files without counting directories."""
        if recursive:
            return len(self._iter_label_files(directory))

        dir_path = Path(directory)
        if not dir_path.exists():
            return 0

        paths = dir_path.glob("*.txt")
        return sum(1 for path in paths if path.is_file())

    def _iter_label_files(self, directory: str) -> List[Path]:
        """Return YOLO label files in deterministic relative-path order."""
        labels_root = Path(directory)
        if not labels_root.exists():
            return []

        return sorted(
            (path for path in labels_root.rglob("*.txt") if path.is_file()),
            key=lambda path: path.relative_to(labels_root).as_posix(),
        )

    def _copy_snapshot_files(self, source_root: Path, target_root: Path, files: List[Path]) -> None:
        """Copy selected snapshot files while preserving relative paths."""
        target_root.mkdir(parents=True, exist_ok=True)
        for file_path in files:
            target_path = target_root / file_path.relative_to(source_root)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file_path, target_path)
    
    def _load_classes(self, classes_file: Optional[str] = None) -> List[str]:
        """加载类别列表"""
        if classes_file and Path(classes_file).exists():
            try:
                with open(classes_file, 'r', encoding='utf-8') as f:
                    classes = [line.strip() for line in f if line.strip()]
                return classes
            except Exception as e:
                self.logger.warning(f"加载类别文件失败: {e}")
        
        return []

    def _new_version_id(self) -> str:
        base_id = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        if base_id not in self.versions:
            return base_id

        suffix = 1
        while f"{base_id}_{suffix}" in self.versions:
            suffix += 1
        return f"{base_id}_{suffix}"
    
    def create_version(
        self,
        name: str,
        description: str = "",
        images_dir: Optional[str] = None,
        labels_dir: Optional[str] = None,
        classes_file: Optional[str] = None,
        create_snapshot: bool = True
    ) -> DatasetVersion:
        """
        创建数据集版本
        
        Args:
            name: 版本名称
            description: 版本描述
            images_dir: 图像目录（None则使用默认路径）
            labels_dir: 标签目录（None则使用默认路径）
            classes_file: 类别文件（可选）
            create_snapshot: 是否创建快照
            
        Returns:
            创建的版本对象
        """
        if images_dir is None:
            images_dir = str(self.datasets_dir / 'images')
        if labels_dir is None:
            labels_dir = str(self.datasets_dir / 'labels')
        
        # 计算数据集哈希
        dataset_hash = self._calculate_dataset_hash(images_dir, labels_dir, classes_file)
        
        # 检查是否已存在相同版本
        for version in self.versions.values():
            if version.dataset_hash == dataset_hash:
                self.logger.info(f"数据集未变化，返回现有版本: {version.version_id}")
                return version
        
        # 创建版本ID
        version_id = self._new_version_id()
        
        # 统计信息
        images_count = self._count_image_files(images_dir, recursive=True)
        labels_count = self._count_label_files(labels_dir, recursive=True)
        classes = self._load_classes(classes_file)
        
        # 统计训练/验证/测试集
        train_count = self._count_image_files(str(Path(images_dir) / 'train'))
        val_count = self._count_image_files(str(Path(images_dir) / 'val'))
        test_count = self._count_image_files(str(Path(images_dir) / 'test'))
        
        # 创建快照
        snapshot_path = ""
        if create_snapshot:
            snapshot_path = self._create_snapshot(version_id, images_dir, labels_dir, classes_file)
        
        # 创建版本对象
        version = DatasetVersion(
            version_id=version_id,
            name=name,
            description=description,
            created_at=datetime.now().isoformat(),
            images_count=images_count,
            labels_count=labels_count,
            classes=classes,
            train_count=train_count,
            val_count=val_count,
            test_count=test_count,
            dataset_hash=dataset_hash,
            snapshot_path=snapshot_path,
            metadata={
                'images_dir': images_dir,
                'labels_dir': labels_dir,
                'classes_file': classes_file
            }
        )
        
        # 保存版本
        self.versions[version_id] = version
        self._save_metadata()
        
        self._total_versions_created += 1
        self.logger.info(f"数据集版本已创建: {version_id} - {name}")
        
        return version
    
    def _create_snapshot(
        self,
        version_id: str,
        images_dir: str,
        labels_dir: str,
        classes_file: Optional[str] = None
    ) -> str:
        """
        创建数据集快照
        
        Args:
            version_id: 版本ID
            images_dir: 图像目录
            labels_dir: 标签目录
            classes_file: 类别文件
            
        Returns:
            快照路径
        """
        snapshot_dir = self.versions_dir / 'snapshots' / version_id
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # 复制图像目录
            images_snapshot = snapshot_dir / 'images'
            images_root = Path(images_dir)
            if images_root.exists():
                self._copy_snapshot_files(
                    images_root,
                    images_snapshot,
                    iter_image_files(images_root, recursive=True),
                )
            
            # 复制标签目录
            labels_snapshot = snapshot_dir / 'labels'
            labels_root = Path(labels_dir)
            if labels_root.exists():
                self._copy_snapshot_files(
                    labels_root,
                    labels_snapshot,
                    self._iter_label_files(str(labels_root)),
                )
            
            # 复制类别文件
            if classes_file and Path(classes_file).exists():
                shutil.copy2(classes_file, snapshot_dir / 'classes.txt')
            
            # 保存元数据
            metadata = {
                'version_id': version_id,
                'created_at': datetime.now().isoformat(),
                'images_dir': str(images_dir),
                'labels_dir': str(labels_dir),
                'classes_file': classes_file
            }
            with open(snapshot_dir / 'metadata.json', 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            
            self._total_snapshots += 1
            self.logger.info(f"数据集快照已创建: {snapshot_dir}")
            
            return str(snapshot_dir)
            
        except Exception as e:
            self.logger.error(f"创建快照失败: {e}", exc_info=True)
            return ""
    
    def rollback_to_version(
        self,
        version_id: str,
        target_images_dir: Optional[str] = None,
        target_labels_dir: Optional[str] = None,
        backup_current: bool = True
    ) -> bool:
        """
        回滚到指定版本
        
        Args:
            version_id: 版本ID
            target_images_dir: 目标图像目录（None则使用版本元数据中的路径）
            target_labels_dir: 目标标签目录（None则使用版本元数据中的路径）
            backup_current: 是否备份当前数据集
            
        Returns:
            是否成功
        """
        if version_id not in self.versions:
            self.logger.error(f"版本不存在: {version_id}")
            return False
        
        version = self.versions[version_id]
        
        if not version.snapshot_path or not Path(version.snapshot_path).exists():
            self.logger.error(f"版本快照不存在: {version_id}")
            return False
        
        try:
            # 确定目标目录
            if target_images_dir is None:
                target_images_dir = version.metadata.get('images_dir', str(self.datasets_dir / 'images'))
            if target_labels_dir is None:
                target_labels_dir = version.metadata.get('labels_dir', str(self.datasets_dir / 'labels'))
            
            # 备份当前数据集
            if backup_current:
                backup_name = f"backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                backup_images = Path(target_images_dir).parent / backup_name / 'images'
                backup_labels = Path(target_labels_dir).parent / backup_name / 'labels'
                
                if Path(target_images_dir).exists():
                    backup_images.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(target_images_dir, backup_images, dirs_exist_ok=True)
                if Path(target_labels_dir).exists():
                    backup_labels.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(target_labels_dir, backup_labels, dirs_exist_ok=True)
                
                self.logger.info(f"当前数据集已备份到: {backup_images.parent}")
            
            # 恢复快照
            snapshot_path = Path(version.snapshot_path)
            snapshot_images = snapshot_path / 'images'
            snapshot_labels = snapshot_path / 'labels'
            
            if snapshot_images.exists():
                if Path(target_images_dir).exists():
                    shutil.rmtree(target_images_dir)
                shutil.copytree(snapshot_images, target_images_dir)
            
            if snapshot_labels.exists():
                if Path(target_labels_dir).exists():
                    shutil.rmtree(target_labels_dir)
                shutil.copytree(snapshot_labels, target_labels_dir)
            
            # 恢复类别文件
            snapshot_classes = snapshot_path / 'classes.txt'
            classes_target = Path(target_labels_dir).parent / 'classes.txt'
            if snapshot_classes.exists():
                shutil.copy2(snapshot_classes, classes_target)
            elif classes_target.exists():
                classes_target.unlink()
            
            self._total_rollbacks += 1
            self.logger.info(f"已回滚到版本: {version_id} - {version.name}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"回滚失败: {e}", exc_info=True)
            return False
    
    def compare_versions(self, version_id1: str, version_id2: str) -> Dict[str, Any]:
        """
        对比两个版本
        
        Args:
            version_id1: 版本1 ID
            version_id2: 版本2 ID
            
        Returns:
            对比结果字典
        """
        if version_id1 not in self.versions or version_id2 not in self.versions:
            return {'error': '版本不存在'}
        
        v1 = self.versions[version_id1]
        v2 = self.versions[version_id2]
        
        comparison = {
            'version1': {
                'id': v1.version_id,
                'name': v1.name,
                'created_at': v1.created_at,
                'images_count': v1.images_count,
                'labels_count': v1.labels_count,
                'classes': v1.classes
            },
            'version2': {
                'id': v2.version_id,
                'name': v2.name,
                'created_at': v2.created_at,
                'images_count': v2.images_count,
                'labels_count': v2.labels_count,
                'classes': v2.classes
            },
            'differences': {
                'images_diff': v2.images_count - v1.images_count,
                'labels_diff': v2.labels_count - v1.labels_count,
                'classes_added': list(set(v2.classes) - set(v1.classes)),
                'classes_removed': list(set(v1.classes) - set(v2.classes)),
                'train_diff': v2.train_count - v1.train_count,
                'val_diff': v2.val_count - v1.val_count,
                'test_diff': v2.test_count - v1.test_count
            }
        }
        
        return comparison
    
    def list_versions(self) -> List[DatasetVersion]:
        """
        列出所有版本
        
        Returns:
            版本列表
        """
        return sorted(self.versions.values(), key=lambda v: v.created_at, reverse=True)
    
    def delete_version(self, version_id: str, delete_snapshot: bool = False) -> bool:
        """
        删除版本
        
        Args:
            version_id: 版本ID
            delete_snapshot: 是否删除快照
            
        Returns:
            是否成功
        """
        if version_id not in self.versions:
            self.logger.error(f"版本不存在: {version_id}")
            return False
        
        try:
            # 删除快照
            if delete_snapshot:
                version = self.versions[version_id]
                if version.snapshot_path and Path(version.snapshot_path).exists():
                    shutil.rmtree(version.snapshot_path)
                    self.logger.info(f"快照已删除: {version.snapshot_path}")
            
            # 删除版本记录
            del self.versions[version_id]
            self._save_metadata()
            
            self.logger.info(f"版本已删除: {version_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"删除版本失败: {e}", exc_info=True)
            return False
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息
        
        Returns:
            统计字典
        """
        return {
            'total_versions': len(self.versions),
            'total_versions_created': self._total_versions_created,
            'total_rollbacks': self._total_rollbacks,
            'total_snapshots': self._total_snapshots
        }


def create_dataset_version_manager(
    datasets_dir: Optional[str] = None,
    versions_dir: Optional[str] = None,
    logger: Optional[logging.Logger] = None
) -> DatasetVersionManager:
    """
    创建数据集版本管理器实例
    
    Args:
        datasets_dir: 数据集根目录
        versions_dir: 版本存储目录
        logger: 日志记录器
        
    Returns:
        DatasetVersionManager实例
    """
    return DatasetVersionManager(datasets_dir, versions_dir, logger)
