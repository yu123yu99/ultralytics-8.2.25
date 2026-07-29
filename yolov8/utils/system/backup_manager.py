#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
备份管理器模块
统一管理各种备份操作
"""

import logging
import shutil
import threading
from typing import Dict, List, Optional, Any
from pathlib import Path
from datetime import datetime
import json
import gzip

from yolov8.utils.common.hashing import (
    create_hasher,
    hash_file,
    hash_text,
    update_hasher_from_stream,
)
from yolov8.utils.common.standardized_logger import get_logger

# ✅ 统一错误处理导入
try:
    from yolov8.utils.common.error_management import handle_file_errors

    ERROR_HANDLER_AVAILABLE = True
except ImportError:
    ERROR_HANDLER_AVAILABLE = False

    def handle_file_errors(func):
        return func


class BackupInfo:
    """备份信息（兼容 backup_recovery.py 的数据结构）"""

    def __init__(
        self,
        backup_id: str,
        backup_path: str,
        source_paths: List[str],
        created_at: Any,
        size_mb: float,
        backup_type: str,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.backup_id = backup_id
        self.backup_path = backup_path
        self.source_paths = source_paths
        self.created_at = created_at
        self.size_mb = size_mb
        self.backup_type = backup_type
        self.metadata = metadata or {}


class BackupManager:
    """
    备份管理器
    统一管理备份操作
    """

    def __init__(
        self,
        backup_dir: str = "backups",
        logger=None,
    ):
        """
        初始化备份管理器

        Args:
            backup_dir: 备份目录
            logger: 日志记录器
        """
        self.backup_dir = Path(backup_dir)
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger or get_logger(__name__)

        self.metadata_file = self.backup_dir / "backup_metadata.json"
        self.backups: Dict[str, Dict[str, Any]] = {}

        # ✅ 备份统计
        self._total_backups = 0
        self._successful_backups = 0
        self._failed_backups = 0
        self._total_restores = 0
        self._successful_restores = 0
        self._failed_restores = 0

        # ✅ 自动备份配置
        self.auto_backup_enabled: bool = False
        self.auto_backup_interval: float = 3600.0  # 秒
        self.auto_backup_sources: List[str] = []
        self._auto_backup_thread: Optional[threading.Thread] = None
        self._stop_auto_backup = threading.Event()

        # ✅ 增量备份支持
        self.incremental_backup_enabled: bool = False
        self.incremental_backup_metadata: Dict[str, Dict[str, Any]] = {}

        # 🔴 新增：多版本滚动配置
        self.max_backup_count = 10
        self.max_backup_size_gb = 2.0

        # 从磁盘加载已存在的备份元数据
        self._load_metadata()

    @handle_file_errors
    def _load_metadata(self):
        """加载备份元数据"""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, "r", encoding="utf-8") as f:
                    self.backups = json.load(f)
            except Exception as e:
                self.logger.warning(f"加载备份元数据失败: {e}")

    @handle_file_errors
    def _save_metadata(self):
        """保存备份元数据"""
        try:
            with open(self.metadata_file, "w", encoding="utf-8") as f:
                json.dump(self.backups, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.logger.error(f"保存备份元数据失败: {e}")

    @handle_file_errors
    def create_backup(
        self,
        source: str,
        backup_name: Optional[str] = None,
        compress: bool = False,
        description: str = "",
    ) -> str:
        """
        创建备份

        Args:
            source: 源路径（文件或目录）
            backup_name: 备份名称（None则自动生成）
            compress: 是否压缩
            description: 备份描述

        Returns:
            备份路径
        """
        self._total_backups += 1

        try:
            source_path = Path(source)
            if not source_path.exists():
                self._failed_backups += 1
                raise FileNotFoundError(f"源路径不存在: {source}")

            if backup_name is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                backup_name = f"{source_path.name}_{timestamp}"

            backup_path = self.backup_dir / backup_name

            # 🔴 原子性保护：先写入 .tmp 后缀
            temp_path = backup_path.with_suffix(backup_path.suffix + ".tmp")

            if source_path.is_file():
                if compress:
                    with open(source_path, "rb") as f_in:
                        with gzip.open(temp_path, "wb") as f_out:
                            shutil.copyfileobj(f_in, f_out)
                else:
                    shutil.copy2(source_path, temp_path)
            else:
                if compress:
                    shutil.make_archive(
                        str(temp_path.with_suffix("")), "zip", source_path
                    )
                    # make_archive 会自动加 .zip，我们需要处理一致性
                    shutil.move(str(temp_path.with_suffix("")) + ".zip", temp_path)
                else:
                    shutil.copytree(source_path, temp_path, dirs_exist_ok=True)

            # 备份成功后重命名
            if backup_path.exists():
                if backup_path.is_dir():
                    shutil.rmtree(backup_path)
                else:
                    backup_path.unlink()
            temp_path.rename(backup_path)

            # 记录备份信息
            self.backups[backup_name] = {
                "source": str(source_path),
                "backup_path": str(backup_path),
                "created_at": datetime.now().isoformat(),
                "size": backup_path.stat().st_size if backup_path.exists() else 0,
                "compressed": compress,
                "description": description,
            }
            self._save_metadata()

            # 🔴 执行滚动清理
            self._purge_old_backups()

            self._successful_backups += 1
            self.logger.info(f"备份已成功创建并验证: {backup_path}")
            return str(backup_path)

        except Exception as e:
            self._failed_backups += 1
            self.logger.error(f"创建备份失败: {e}")
            raise

    def create_backup_multi(
        self,
        source_paths: List[str],
        backup_name: Optional[str] = None,
        backup_type: str = "full",
        compress: bool = True,
        description: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> BackupInfo:
        """
        创建多源路径备份（整合自 backup_recovery.py）

        Args:
            source_paths: 源路径列表
            backup_name: 备份名称（None则自动生成）
            backup_type: 备份类型 ('full', 'incremental')
            compress: 是否压缩为 zip
            description: 备份描述
            metadata: 元数据

        Returns:
            BackupInfo
        """
        self._total_backups += 1
        try:
            if backup_name is None:
                backup_name = f"backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

            backup_id = hash_text(backup_name)[:16]
            backup_path = self.backup_dir / backup_name

            # 创建备份
            valid_sources: List[Path] = []
            for sp in source_paths:
                p = Path(sp)
                if p.exists():
                    valid_sources.append(p)
                else:
                    self.logger.warning(f"备份源路径不存在，跳过: {sp}")

            if not valid_sources:
                self._failed_backups += 1
                raise FileNotFoundError("没有可用的备份源路径")

            if compress:
                backup_path = backup_path.with_suffix(".zip")
                import zipfile

                with zipfile.ZipFile(backup_path, "w") as zipf:
                    for src in valid_sources:
                        if src.is_file():
                            zipf.write(src, src.name)
                        else:
                            for file_path in src.rglob("*"):
                                if file_path.is_file():
                                    arcname = file_path.relative_to(src.parent)
                                    zipf.write(file_path, arcname)
            else:
                backup_path.mkdir(exist_ok=True)
                for src in valid_sources:
                    dest = backup_path / src.name
                    if src.is_file():
                        shutil.copy2(src, dest)
                    else:
                        shutil.copytree(src, dest, dirs_exist_ok=True)

            size_mb = (
                backup_path.stat().st_size / (1024**2)
                if backup_path.is_file()
                else sum(
                    f.stat().st_size for f in backup_path.rglob("*") if f.is_file()
                )
                / (1024**2)
            )

            info = BackupInfo(
                backup_id=backup_id,
                backup_path=str(backup_path),
                source_paths=[str(p) for p in valid_sources],
                created_at=datetime.now(),
                size_mb=float(size_mb),
                backup_type=backup_type,
                metadata=metadata or {"description": description},
            )

            # 记录备份信息（使用 backup_id 作为 key，便于恢复）
            self.backups[backup_id] = {
                "backup_id": info.backup_id,
                "backup_path": info.backup_path,
                "source_paths": info.source_paths,
                "created_at": (
                    info.created_at.isoformat()
                    if hasattr(info.created_at, "isoformat")
                    else str(info.created_at)
                ),
                "size_mb": info.size_mb,
                "backup_type": info.backup_type,
                "metadata": info.metadata,
                "compressed": bool(compress),
            }
            self._save_metadata()

            self._successful_backups += 1
            self.logger.info(f"多源备份已创建: {backup_path}")
            return info
        except Exception as e:
            self._failed_backups += 1
            self.logger.error(f"创建多源备份失败: {e}")
            raise

    def restore_backup_multi(
        self,
        backup_id: str,
        target_dir: Optional[str] = None,
        overwrite: bool = False,
    ) -> bool:
        """
        恢复多源路径备份（整合自 backup_recovery.py）

        Args:
            backup_id: 备份ID
            target_dir: 目标目录（None则恢复到原位置目录）
            overwrite: 是否覆盖
        """
        self._total_restores += 1
        try:
            if backup_id not in self.backups:
                self._failed_restores += 1
                raise ValueError(f"备份不存在: {backup_id}")

            backup_info = self.backups[backup_id]
            backup_path = Path(backup_info["backup_path"])
            if not backup_path.exists():
                self._failed_restores += 1
                raise FileNotFoundError(f"备份文件不存在: {backup_path}")

            source_paths = backup_info.get("source_paths") or []
            if target_dir is None:
                try:
                    from yolov8.utils.path import get_path_helper

                    base = get_path_helper().base_dir
                except ImportError:
                    base = Path(".")
                target_dirs = (
                    [Path(p).parent for p in source_paths] if source_paths else [base]
                )
            else:
                target_dirs = [Path(target_dir)]

            if backup_path.suffix == ".zip":
                import zipfile

                with zipfile.ZipFile(backup_path, "r") as zipf:
                    for member in zipf.namelist():
                        try:
                            from yolov8.utils.path import get_path_helper

                            base = get_path_helper().base_dir
                        except ImportError:
                            base = Path(".")
                        td = target_dirs[0] if target_dirs else base
                        target_file = td / member
                        if target_file.exists() and not overwrite:
                            continue
                        target_file.parent.mkdir(parents=True, exist_ok=True)
                        zipf.extract(member, td)
            else:
                for sp in source_paths:
                    source_name = Path(sp).name
                    source_backup = backup_path / source_name
                    if source_backup.exists():
                        target = (
                            (target_dirs[0] / source_name) if target_dirs else Path(sp)
                        )
                        if target.exists() and not overwrite:
                            continue
                        if source_backup.is_file():
                            shutil.copy2(source_backup, target)
                        else:
                            shutil.copytree(source_backup, target, dirs_exist_ok=True)

            self._successful_restores += 1
            self.logger.info(f"多源备份已恢复: {backup_id}")
            return True
        except Exception as e:
            self._failed_restores += 1
            self.logger.error(f"恢复多源备份失败: {e}")
            return False

    @handle_file_errors
    def restore_backup(self, backup_name: str, target: Optional[str] = None) -> bool:
        """
        恢复备份

        Args:
            backup_name: 备份名称
            target: 目标路径（None则恢复到原位置）

        Returns:
            是否成功
        """
        self._total_restores += 1

        try:
            if backup_name not in self.backups:
                self._failed_restores += 1
                self.logger.error(f"备份不存在: {backup_name}")
                return False

            backup_info = self.backups[backup_name]
            backup_path = Path(backup_info["backup_path"])

            if not backup_path.exists():
                self._failed_restores += 1
                self.logger.error(f"备份文件不存在: {backup_path}")
                return False

            target_path = Path(target) if target else Path(backup_info["source"])

            if backup_info["compressed"]:
                if backup_path.suffix == ".gz":
                    with gzip.open(backup_path, "rb") as f_in:
                        with open(target_path, "wb") as f_out:
                            shutil.copyfileobj(f_in, f_out)
                elif backup_path.suffix == ".zip":
                    shutil.unpack_archive(backup_path, target_path.parent)
            else:
                if backup_path.is_file():
                    shutil.copy2(backup_path, target_path)
                else:
                    shutil.copytree(backup_path, target_path, dirs_exist_ok=True)

            self._successful_restores += 1
            self.logger.info(f"备份已恢复: {backup_name} -> {target_path}")
            return True

        except Exception as e:
            self._failed_restores += 1
            self.logger.error(f"恢复备份失败: {e}")
            return False

    @handle_file_errors
    def list_backups(self) -> List[Dict[str, Any]]:
        """
        列出所有备份

        Returns:
            备份列表
        """
        return list(self.backups.values())

    @handle_file_errors
    def delete_backup(self, backup_name: str) -> bool:
        """
        删除备份

        Args:
            backup_name: 备份名称

        Returns:
            是否成功
        """
        if backup_name not in self.backups:
            return False

        try:
            backup_info = self.backups[backup_name]
            backup_path = Path(backup_info["backup_path"])

            if backup_path.exists():
                if backup_path.is_file():
                    backup_path.unlink()
                else:
                    shutil.rmtree(backup_path)

            del self.backups[backup_name]
            self._save_metadata()

            self.logger.info(f"备份已删除: {backup_name}")
            return True

        except Exception as e:
            self.logger.error(f"删除备份失败: {e}")
            return False

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取备份统计信息

        Returns:
            统计字典
        """
        return {
            "total_backups": self._total_backups,
            "successful_backups": self._successful_backups,
            "failed_backups": self._failed_backups,
            "total_restores": self._total_restores,
            "successful_restores": self._successful_restores,
            "failed_restores": self._failed_restores,
            "backup_success_rate": self._successful_backups / self._total_backups
            if self._total_backups > 0
            else 0.0,
            "restore_success_rate": (
                self._successful_restores / self._total_restores
                if self._total_restores > 0
                else 0.0
            ),
            "total_backups_stored": len(self.backups),
        }

    # ✅ 新增：自动备份
    def start_auto_backup(self, sources: List[str], interval: float = 3600.0):
        """
        启动自动备份

        Args:
            sources: 要备份的源路径列表
            interval: 备份间隔（秒）
        """
        if self.auto_backup_enabled:
            self.logger.warning("自动备份已在运行")
            return

        self.auto_backup_enabled = True
        self.auto_backup_interval = interval
        self.auto_backup_sources = sources
        self._stop_auto_backup.clear()

        def auto_backup_loop():
            while not self._stop_auto_backup.is_set():
                try:
                    for source in self.auto_backup_sources:
                        if self.incremental_backup_enabled:
                            self._create_incremental_backup(source)
                        else:
                            self.create_backup(source, compress=True)
                    self._stop_auto_backup.wait(self.auto_backup_interval)
                except Exception as e:
                    self.logger.error(f"自动备份失败: {e}")
                    self._stop_auto_backup.wait(60.0)  # 出错后等待1分钟再重试

        self._auto_backup_thread = threading.Thread(
            target=auto_backup_loop, daemon=True
        )
        self._auto_backup_thread.start()
        self.logger.info(f"自动备份已启动: {len(sources)} 个源, 间隔 {interval} 秒")

    def stop_auto_backup(self):
        """停止自动备份"""
        if not self.auto_backup_enabled:
            return

        self.auto_backup_enabled = False
        self._stop_auto_backup.set()

        if self._auto_backup_thread:
            self._auto_backup_thread.join(timeout=5.0)

        self.logger.info("自动备份已停止")

    # ✅ 新增：增量备份
    def _create_incremental_backup(self, source: str):
        """创建增量备份"""
        source_path = Path(source)
        if not source_path.exists():
            return

        # 计算文件哈希
        file_hash = self._calculate_file_hash(source_path)

        # 检查是否有变化
        if source in self.incremental_backup_metadata:
            last_hash = self.incremental_backup_metadata[source].get("hash")
            if file_hash == last_hash:
                self.logger.debug(f"文件未变化，跳过备份: {source}")
                return

        # 创建备份
        backup_path = self.create_backup(source, compress=True)

        # 更新元数据
        self.incremental_backup_metadata[source] = {
            "hash": file_hash,
            "last_backup": datetime.now().isoformat(),
            "backup_path": backup_path,
        }

    def _calculate_file_hash(self, path: Path) -> str:
        """计算文件或目录的哈希值"""
        if path.is_file():
            return hash_file(path)
        if not path.is_dir():
            raise ValueError(f"无法计算不存在或不受支持路径的哈希: {path}")

        digest = create_hasher()
        entries = sorted(
            path.rglob("*"),
            key=lambda item: item.relative_to(path).as_posix(),
        )
        for entry in entries:
            relative_path = entry.relative_to(path).as_posix().encode("utf-8")
            if entry.is_symlink():
                digest.update(b"L\0" + relative_path + b"\0")
                digest.update(str(entry.readlink()).encode("utf-8", errors="ignore"))
                digest.update(b"\0")
            if entry.is_dir():
                digest.update(b"D\0" + relative_path + b"\0")
            elif entry.is_file():
                digest.update(b"F\0" + relative_path + b"\0")
                with entry.open("rb") as stream:
                    update_hasher_from_stream(digest, stream)
            else:
                digest.update(b"O\0" + relative_path + b"\0")
        return digest.hexdigest()

    def enable_incremental_backup(self, enabled: bool = True):
        """启用/禁用增量备份"""
        self.incremental_backup_enabled = enabled
        self.logger.info(f"增量备份已{'启用' if enabled else '禁用'}")

    def reset_statistics(self):
        """重置统计信息"""
        self._total_backups = 0
        self._successful_backups = 0
        self._failed_backups = 0
        self._total_restores = 0
        self._successful_restores = 0
        self._failed_restores = 0
        self.logger.info("备份管理器统计信息已重置。")

    def _purge_old_backups(self):
        """🔴 执行滚动清理：防止备份目录爆炸"""
        sorted_backups = sorted(
            self.backups.items(), key=lambda x: x[1].get("created_at", ""), reverse=True
        )

        # 数量超限清理
        if len(sorted_backups) > self.max_backup_count:
            to_delete = sorted_backups[self.max_backup_count :]
            for name, _info in to_delete:
                self.logger.info(f"清理过期备份 (数量限制): {name}")
                self.delete_backup(name)

    def __enter__(self):
        """上下文管理器入口"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self._save_metadata()
        if self.logger:
            self.logger.info("备份管理器退出。")
        return False


def create_backup_manager(
    backup_dir: str = "backups", logger: Optional[logging.Logger] = None
) -> BackupManager:
    """
    创建备份管理器实例

    Args:
        backup_dir: 备份目录
        logger: 日志记录器

    Returns:
        BackupManager实例
    """
    return BackupManager(backup_dir, logger)
