"""Transactional whole-directory snapshots for dataset recovery."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import stat
import tempfile
import time
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

from yolov8.data.dataset_archive_config import DatasetArchiveSettings
from yolov8.utils.common.file import atomic_write
from yolov8.utils.common.filesystem_retry import retry_filesystem_access_error
from yolov8.utils.common.hashing import create_hasher
from yolov8.utils.common.interprocess_file_lock import interprocess_file_lock


logger = logging.getLogger(__name__)
_VERSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


class SnapshotCancelled(RuntimeError):
    """Raised when a snapshot or restore is explicitly cancelled."""


class DatasetVersionManager:
    """Manage integrity-checked ZIP snapshots for one dataset root."""

    def __init__(
        self,
        root_dataset_path: str,
        snapshot_repo_dir: str | None = None,
        *,
        cfg: Any = None,
    ) -> None:
        self.settings = DatasetArchiveSettings.from_config(cfg)
        self.root_data = Path(root_dataset_path).expanduser()
        configured_repo = (
            Path(snapshot_repo_dir).expanduser()
            if snapshot_repo_dir is not None
            else self.settings.repo_dir
        )
        self.repo_dir = configured_repo.resolve()
        root_resolved = self.root_data.resolve()
        if self.repo_dir == root_resolved or root_resolved in self.repo_dir.parents:
            raise ValueError("Snapshot repository cannot be inside the dataset root")
        backup_resolved = self.settings.rollback_backup_dir.expanduser().resolve()
        if self.settings.keep_rollback_backup and (
            backup_resolved == root_resolved or root_resolved in backup_resolved.parents
        ):
            raise ValueError("Rollback backup directory cannot be inside the dataset root")
        self.repo_dir.mkdir(parents=True, exist_ok=True)
        self._lock_file = self.repo_dir / ".dataset_snapshots.lock"
        self._filesystem_retry_settings = self.settings.filesystem_retry_policy

    def _replace(self, source: Path, destination: Path) -> None:
        retry_filesystem_access_error(
            lambda: os.replace(source, destination),
            self._filesystem_retry_settings,
        )

    def _repository_lock(
        self,
        should_cancel: Callable[[], bool] | None = None,
    ):
        return interprocess_file_lock(
            self._lock_file,
            timeout_ms=self.settings.repository_lock_timeout_ms,
            poll_ms=self.settings.repository_lock_poll_ms,
            should_cancel=should_cancel,
        )

    @staticmethod
    def _check_cancel(should_cancel: Callable[[], bool] | None) -> None:
        if should_cancel is not None and should_cancel():
            raise SnapshotCancelled("数据集快照操作已取消")

    @staticmethod
    def _validate_version_id(version_id: str) -> str:
        normalized = str(version_id or "").strip()
        if not _VERSION_ID_PATTERN.fullmatch(normalized):
            raise ValueError("快照版本 ID 格式无效")
        return normalized

    def _new_version_id(self) -> str:
        timestamp = time.strftime(self.settings.timestamp_format)
        if not re.fullmatch(r"[A-Za-z0-9_-]+", timestamp):
            raise ValueError("data.versioning.timestamp_format 生成了不安全的版本 ID")
        base_id = f"v_{timestamp}"
        version_id = base_id
        suffix = 1
        while (self.repo_dir / f"{version_id}.zip").exists() or (
            self.repo_dir / f"{version_id}.json"
        ).exists():
            version_id = f"{base_id}_{suffix}"
            suffix += 1
        return version_id

    def _iter_source_files(
        self,
        should_cancel: Callable[[], bool] | None = None,
    ) -> list[Path]:
        if not self.root_data.is_dir():
            raise FileNotFoundError(f"底层图库 {self.root_data} 不存在或不是目录。")
        files: list[Path] = []
        for path in self.root_data.rglob("*"):
            self._check_cancel(should_cancel)
            if path.is_file() and not path.is_symlink():
                files.append(path)
        files = sorted(
            files,
            key=lambda path: path.relative_to(self.root_data).as_posix(),
        )
        if len(files) > self.settings.max_files:
            raise ValueError(
                f"数据集文件数 {len(files)} 超过限制 {self.settings.max_files}"
            )
        total_bytes = 0
        for path in files:
            self._check_cancel(should_cancel)
            total_bytes += path.stat().st_size
        if total_bytes > self.settings.max_uncompressed_bytes:
            raise ValueError(
                "数据集未压缩大小超过配置上限："
                f"{total_bytes} > {self.settings.max_uncompressed_bytes}"
            )
        return files

    def _stream_file_into_archive(
        self,
        archive: zipfile.ZipFile,
        source: Path,
        relative_path: str,
        should_cancel: Callable[[], bool] | None,
    ) -> dict[str, Any]:
        hasher = create_hasher()
        size = 0
        with source.open("rb") as reader, archive.open(relative_path, "w") as writer:
            while True:
                self._check_cancel(should_cancel)
                chunk = reader.read(self.settings.io_chunk_bytes)
                if not chunk:
                    break
                writer.write(chunk)
                hasher.update(chunk)
                size += len(chunk)
        return {"sha256": hasher.hexdigest(), "size": size}

    @classmethod
    def _file_hash(
        cls,
        path: Path,
        chunk_bytes: int,
        should_cancel: Callable[[], bool] | None = None,
    ) -> str:
        hasher = create_hasher()
        with path.open("rb") as stream:
            while True:
                cls._check_cancel(should_cancel)
                chunk = stream.read(chunk_bytes)
                if not chunk:
                    break
                hasher.update(chunk)
        return hasher.hexdigest()

    def create_snapshot(
        self,
        message: str = "Auto-snapshot",
        *,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Create an atomic ZIP snapshot and its integrity manifest."""
        try:
            with self._repository_lock(should_cancel):
                return self._create_snapshot_locked(message, should_cancel)
        except InterruptedError as exc:
            return {"cancelled": True, "error": str(exc)}
        except (OSError, TimeoutError) as exc:
            return {"error": f"Failed to create snapshot: {exc}"}

    def _create_snapshot_locked(
        self,
        message: str,
        should_cancel: Callable[[], bool] | None,
    ) -> dict[str, Any]:
        try:
            files = self._iter_source_files(should_cancel)
            self._check_cancel(should_cancel)
            version_id = self._new_version_id()
        except SnapshotCancelled as exc:
            return {"cancelled": True, "error": str(exc)}
        except (FileNotFoundError, OSError, ValueError) as exc:
            return {"error": str(exc)}

        zip_path = self.repo_dir / f"{version_id}.zip"
        meta_path = self.repo_dir / f"{version_id}.json"
        temporary_zip = self.repo_dir / f".{version_id}.{uuid4().hex}.tmp"
        logger.info("[VersionManager] 创建数据集快照 %s -> %s", version_id, zip_path)

        try:
            manifest: dict[str, dict[str, Any]] = {}
            with zipfile.ZipFile(
                temporary_zip,
                "w",
                zipfile.ZIP_DEFLATED,
                compresslevel=self.settings.compression_level,
                allowZip64=True,
            ) as archive:
                for source in files:
                    self._check_cancel(should_cancel)
                    relative = source.relative_to(self.root_data).as_posix()
                    manifest[relative] = self._stream_file_into_archive(
                        archive,
                        source,
                        relative,
                        should_cancel,
                    )
            self._check_cancel(should_cancel)
            archive_hash = self._file_hash(
                temporary_zip,
                self.settings.io_chunk_bytes,
                should_cancel,
            )
            self._replace(temporary_zip, zip_path)
            meta = {
                "schema_version": 2,
                "version_id": version_id,
                "created_at": time.strftime(self.settings.created_at_format),
                "created_at_ns": time.time_ns(),
                "message": str(message or "").strip(),
                "file_count": len(manifest),
                "uncompressed_size_bytes": sum(
                    int(item["size"]) for item in manifest.values()
                ),
                "zip_size_bytes": zip_path.stat().st_size,
                "zip_size_mb": round(zip_path.stat().st_size / (1024 * 1024), 2),
                "archive_sha256": archive_hash,
                "original_path": str(self.root_data.resolve()),
                "manifest": manifest,
            }
            if not atomic_write(
                meta_path,
                json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
                filesystem_retry_settings=self._filesystem_retry_settings,
            ):
                raise OSError(f"无法写入快照元数据: {meta_path}")
            return meta
        except SnapshotCancelled as exc:
            for path in (temporary_zip, zip_path, meta_path):
                if path.exists():
                    try:
                        path.unlink()
                    except OSError:
                        logger.warning("Unable to clean cancelled snapshot file: %s", path)
            return {"cancelled": True, "error": str(exc)}
        except Exception as exc:
            for path in (temporary_zip, zip_path, meta_path):
                if path.exists():
                    try:
                        path.unlink()
                    except OSError:
                        logger.warning("无法清理失败的快照文件: %s", path)
            return {"error": f"创建快照失败: {exc}"}

    def list_snapshots(self) -> list[dict[str, Any]]:
        """List valid metadata records, newest version ID first."""
        with self._repository_lock():
            return self._list_snapshots_locked()

    def _list_snapshots_locked(self) -> list[dict[str, Any]]:
        metas: list[dict[str, Any]] = []
        for metadata_path in self.repo_dir.glob("*.json"):
            try:
                if metadata_path.is_symlink():
                    raise ValueError("Snapshot metadata cannot be a symbolic link")
                payload = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
                if not isinstance(payload, dict) or not isinstance(
                    payload.get("version_id"), str
                ):
                    logger.warning(
                        "[VersionManager] Ignoring invalid snapshot metadata: %s",
                        metadata_path,
                    )
                    continue
                version_id = self._validate_version_id(payload["version_id"])
                archive_path = self.repo_dir / f"{version_id}.zip"
                if (
                    metadata_path.stem != version_id
                    or not archive_path.is_file()
                    or archive_path.is_symlink()
                ):
                    logger.warning(
                        "[VersionManager] Ignoring orphaned snapshot metadata: %s",
                        metadata_path,
                    )
                    continue
                metas.append(payload)
            except Exception as exc:
                logger.warning(
                    "[VersionManager] Failed to read snapshot metadata %s: %s",
                    metadata_path,
                    exc,
                )
        return sorted(
            metas,
            key=self._snapshot_sort_key,
            reverse=True,
        )

    @staticmethod
    def _snapshot_sort_key(item: dict[str, Any]) -> tuple[int, str, str]:
        try:
            created_at_ns = int(item.get("created_at_ns", 0) or 0)
        except (TypeError, ValueError, OverflowError):
            created_at_ns = 0
        return (
            created_at_ns,
            str(item.get("created_at", "")),
            str(item.get("version_id", "")),
        )

    @staticmethod
    def _safe_member_path(member_name: str) -> PurePosixPath:
        normalized = str(member_name or "").replace("\\", "/")
        path = PurePosixPath(normalized)
        if (
            not normalized
            or path.is_absolute()
            or any(part in {"", ".", ".."} for part in path.parts)
            or (path.parts and ":" in path.parts[0])
        ):
            raise ValueError(f"快照包含不安全路径: {member_name}")
        return path

    def _validate_archive(
        self,
        archive: zipfile.ZipFile,
    ) -> list[tuple[zipfile.ZipInfo, PurePosixPath]]:
        validated: list[tuple[zipfile.ZipInfo, PurePosixPath]] = []
        seen: set[str] = set()
        total_size = 0
        for info in archive.infolist():
            if info.is_dir():
                continue
            relative = self._safe_member_path(info.filename)
            key = relative.as_posix().casefold()
            if key in seen:
                raise ValueError(f"快照包含重复路径: {relative}")
            seen.add(key)
            mode = (info.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise ValueError(f"快照包含不允许的符号链接: {relative}")
            if info.flag_bits & 0x1:
                raise ValueError(f"快照包含加密文件，无法验证: {relative}")
            total_size += int(info.file_size)
            if total_size > self.settings.max_uncompressed_bytes:
                raise ValueError("快照解压大小超过配置上限")
            validated.append((info, relative))
        if len(validated) > self.settings.max_files:
            raise ValueError("快照文件数量超过配置上限")
        return validated

    def _load_metadata(self, version_id: str) -> dict[str, Any] | None:
        path = self.repo_dir / f"{version_id}.json"
        if not path.is_file():
            return None
        if path.is_symlink():
            raise ValueError("Snapshot metadata cannot be a symbolic link")
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict):
            return None
        if payload.get("version_id") not in {None, version_id}:
            raise ValueError("Snapshot metadata version ID does not match the archive")
        return payload

    def _extract_and_verify(
        self,
        zip_path: Path,
        staging: Path,
        metadata: dict[str, Any] | None,
        should_cancel: Callable[[], bool] | None,
    ) -> tuple[int, bool]:
        if metadata and metadata.get("archive_sha256"):
            observed_hash = self._file_hash(
                zip_path,
                self.settings.io_chunk_bytes,
                should_cancel,
            )
            if observed_hash != metadata["archive_sha256"]:
                raise ValueError("快照 ZIP 哈希校验失败")

        manifest = metadata.get("manifest") if metadata else None
        if manifest is not None and not isinstance(manifest, dict):
            raise ValueError("快照清单格式无效")
        with zipfile.ZipFile(zip_path, "r") as archive:
            members = self._validate_archive(archive)
            if isinstance(manifest, dict):
                member_names = {relative.as_posix() for _, relative in members}
                if member_names != set(manifest):
                    raise ValueError("快照内容与元数据清单不一致")
            for info, relative in members:
                self._check_cancel(should_cancel)
                destination = staging.joinpath(*relative.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                hasher = create_hasher()
                written = 0
                with archive.open(info, "r") as reader, destination.open("wb") as writer:
                    while True:
                        self._check_cancel(should_cancel)
                        chunk = reader.read(self.settings.io_chunk_bytes)
                        if not chunk:
                            break
                        writer.write(chunk)
                        hasher.update(chunk)
                        written += len(chunk)
                if isinstance(manifest, dict):
                    expected = manifest.get(relative.as_posix(), {})
                    if (
                        not isinstance(expected, dict)
                        or int(expected.get("size", -1)) != written
                        or expected.get("sha256") != hasher.hexdigest()
                    ):
                        raise ValueError(f"快照文件完整性校验失败: {relative}")
        return len(members), isinstance(manifest, dict)

    def _preserve_backup(self, backup: Path, version_id: str) -> Path | None:
        if not backup.exists():
            return None
        if not self.settings.keep_rollback_backup:
            shutil.rmtree(backup)
            return None
        backup_root = self.settings.rollback_backup_dir.expanduser().resolve()
        backup_root.mkdir(parents=True, exist_ok=True)
        dataset_token = self.root_data.name[:32] or "dataset"
        version_token = version_id[:48]
        timestamp_token = time.strftime(self.settings.timestamp_format)[:24]
        destination = backup_root / (
            f"{dataset_token}_{version_token}_{timestamp_token}_{uuid4().hex[:12]}"
        )
        while destination.exists():
            destination = backup_root / (
                f"{dataset_token}_{version_token}_{timestamp_token}_{uuid4().hex[:12]}"
            )
        shutil.move(str(backup), str(destination))
        return destination

    def rollback_to(
        self,
        version_id: str,
        *,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Validate, stage, and atomically swap one snapshot into place."""
        try:
            with self._repository_lock(should_cancel):
                return self._rollback_to_locked(version_id, should_cancel)
        except InterruptedError as exc:
            return {"cancelled": True, "error": str(exc)}
        except (OSError, TimeoutError) as exc:
            return {"error": f"Failed to roll back dataset: {exc}"}

    def _rollback_to_locked(
        self,
        version_id: str,
        should_cancel: Callable[[], bool] | None,
    ) -> dict[str, Any]:
        try:
            safe_version_id = self._validate_version_id(version_id)
        except ValueError as exc:
            return {"error": str(exc)}
        zip_path = self.repo_dir / f"{safe_version_id}.zip"
        if not zip_path.is_file() or zip_path.is_symlink():
            return {"error": f"在仓库中未找到对应载体: {zip_path}"}

        target = self.root_data.resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(prefix=f".{target.name}.restore_", dir=str(target.parent))
        )
        backup = target.parent / f".{target.name}.rollback_{uuid4().hex}"
        swapped = False
        try:
            metadata = self._load_metadata(safe_version_id)
            restored_files, integrity_verified = self._extract_and_verify(
                zip_path,
                staging,
                metadata,
                should_cancel,
            )
            self._check_cancel(should_cancel)
            if target.exists():
                self._replace(target, backup)
            try:
                self._replace(staging, target)
                swapped = True
            except Exception:
                if backup.exists() and not target.exists():
                    self._replace(backup, target)
                raise
            backup_path = self._preserve_backup(backup, safe_version_id)
            return {
                "success": True,
                "message": f"成功回滚至 {safe_version_id}",
                "restored_files": restored_files,
                "integrity_verified": integrity_verified,
                "backup_path": str(backup_path) if backup_path else "",
            }
        except SnapshotCancelled as exc:
            if swapped and backup.exists():
                failed_target = target.parent / f".{target.name}.failed_{uuid4().hex}"
                self._replace(target, failed_target)
                self._replace(backup, target)
                shutil.rmtree(failed_target, ignore_errors=True)
            return {"cancelled": True, "error": str(exc)}
        except Exception as exc:
            if swapped and backup.exists():
                failed_target = target.parent / f".{target.name}.failed_{uuid4().hex}"
                self._replace(target, failed_target)
                self._replace(backup, target)
                shutil.rmtree(failed_target, ignore_errors=True)
            return {"error": f"回滚失败，原数据集保持不变: {exc}"}
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            if backup.exists() and not swapped:
                if not target.exists():
                    self._replace(backup, target)
                elif backup != target:
                    shutil.rmtree(backup, ignore_errors=True)


__all__ = ["DatasetVersionManager", "SnapshotCancelled"]
