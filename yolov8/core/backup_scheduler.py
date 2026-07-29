#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/core/backup_scheduler.py — 配置与数据定时快照备份器

功能：
  - 后台守护线程，每天在指定时间（默认 02:00）执行一次全量备份
  - 备份内容：
      * config.yaml（全局配置）
      * data/audit.db（巡检审计数据库）
      * yolov8/core/alert_rules/（报警规则 JSON 目录）
  - 压缩格式：backup_YYYYMMDD_HHMMSS.zip（ZIP DEFLATED）
  - 滚动策略：保留最近 max_backups 个备份，自动删除最旧的
  - backup_now() 立即备份（同步，供 GUI 按钮调用）
  - restore(zip_path) 解压还原（同步，覆盖原文件，需重启生效）
  - list_backups() 返回所有备份文件信息列表

配置键（config.yaml）：
  backup.dir          备份保存目录（默认 data/backups）
  backup.time_hhmm    每日备份时间（默认 "02:00"）
  backup.max_count    最多保留数量（默认 7）

严禁引入任何 Qt / GUI 依赖。
"""
from __future__ import annotations

import logging
import threading
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_CFG_BACKUP_DIR   = "backup.dir"
_CFG_BACKUP_TIME  = "backup.time_hhmm"
_CFG_MAX_BACKUPS  = "backup.max_count"

_DEFAULT_BACKUP_DIR   = "data/backups"
_DEFAULT_BACKUP_TIME  = "02:00"
_DEFAULT_MAX_BACKUPS  = 7

# 默认备份目标：(工作区相对路径, zip 内存档路径)
_BACKUP_TARGETS = [
    ("config.yaml",             "config.yaml"),
    ("data/audit.db",           "data/audit.db"),
    ("yolov8/core/alert_rules", "yolov8/core/alert_rules"),
]


class BackupScheduler:
    """
    配置与数据定时快照备份器（全局单例，后台线程）。

    用法::

        sched = BackupScheduler.instance(cfg)
        sched.start()

        # GUI 调用
        zip_path = sched.backup_now()      # 立即备份
        sched.restore(zip_path)            # 还原（需重启）
        items    = sched.list_backups()    # 列出所有备份
        status   = sched.get_status()      # 获取当前状态

        sched.stop()
    """

    _instance: Optional["BackupScheduler"] = None
    _class_lock = threading.Lock()

    @classmethod
    def instance(cls, cfg: Any = None) -> "BackupScheduler":
        with cls._class_lock:
            if cls._instance is None:
                cls._instance = cls(cfg)
            return cls._instance

    def __init__(self, cfg: Any = None) -> None:
        self._cfg      = cfg
        self._stop_evt = threading.Event()
        self._thread:  Optional[threading.Thread] = None
        self._running  = False
        self._last_backup_path: str = ""
        self._last_error:       str = ""

    # ------------------------------------------------------------------
    # 配置属性
    # ------------------------------------------------------------------

    def _c(self, key: str, default):
        if self._cfg:
            try:
                return self._cfg.get(key, default=default)
            except Exception as exc:
                logger.debug("[BackupScheduler] Failed to read config key %s: %s", key, exc)
        return default

    @property
    def backup_dir(self) -> Path:
        return Path(str(self._c(_CFG_BACKUP_DIR, _DEFAULT_BACKUP_DIR)))

    @property
    def backup_time(self) -> str:
        return str(self._c(_CFG_BACKUP_TIME, _DEFAULT_BACKUP_TIME))

    @property
    def max_backups(self) -> int:
        return int(self._c(_CFG_MAX_BACKUPS, _DEFAULT_MAX_BACKUPS))

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def start(self) -> None:
        """启动定时后台线程。"""
        if self._running:
            return
        self._running = True
        self._stop_evt.clear()
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="BackupScheduler"
        )
        self._thread.start()
        logger.info(
            f"[BackupScheduler] 定时备份已启动，每日 {self.backup_time} 执行"
        )

    def stop(self) -> None:
        """优雅停止。"""
        self._running = False
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=5)
        logger.info("[BackupScheduler] 已停止")

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def backup_now(self) -> str:
        """
        立即执行一次全量备份（同步）。

        Returns:
            成功时返回 zip 文件绝对路径，失败时返回空字符串。
        """
        self._last_error = ""
        try:
            path = self._do_backup()
            self._last_backup_path = str(path)
            self._rotate()
            logger.info(f"[BackupScheduler] 手动备份完成: {path.name}")
            return str(path)
        except Exception as exc:
            self._last_error = str(exc)
            logger.error(f"[BackupScheduler] 手动备份失败: {exc}", exc_info=True)
            return ""

    def restore(self, zip_path: str) -> bool:
        """
        从指定 zip 文件还原配置（同步，解压后覆盖原文件）。

        注意：还原后需要手动重启软件使配置生效。

        Returns:
            True 成功，False 失败。
        """
        p = Path(zip_path)
        if not p.exists():
            logger.error(f"[BackupScheduler] 还原失败：文件不存在 {zip_path}")
            return False
        try:
            with zipfile.ZipFile(str(p), "r") as zf:
                zf.extractall(".")
            logger.info(f"[BackupScheduler] 还原成功（请重启软件）: {zip_path}")
            return True
        except Exception as exc:
            logger.error(f"[BackupScheduler] 还原异常: {exc}")
            return False

    def list_backups(self) -> List[Dict]:
        """
        返回备份目录下所有快照文件信息列表（按时间倒序）。

        每项包含: path / name / size_mb / created_at
        """
        bdir = self.backup_dir
        if not bdir.exists():
            return []
        result = []
        for p in sorted(
            bdir.glob("backup_*.zip"),
            key=lambda x: x.stat().st_mtime,
            reverse=True,
        ):
            stat = p.stat()
            result.append({
                "path":       str(p),
                "name":       p.name,
                "size_mb":    round(stat.st_size / 1e6, 2),
                "created_at": datetime.fromtimestamp(stat.st_mtime).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
            })
        return result

    def get_status(self) -> Dict:
        """返回当前调度器状态（供 GUI 展示）。"""
        return {
            "running":          self._running,
            "backup_dir":       str(self.backup_dir),
            "backup_time":      self.backup_time,
            "max_backups":      self.max_backups,
            "last_backup_path": self._last_backup_path,
            "last_error":       self._last_error,
            "backup_count":     len(self.list_backups()),
        }

    # ------------------------------------------------------------------
    # 后台循环
    # ------------------------------------------------------------------

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            wait_sec = self._seconds_until_next_run()
            logger.debug(
                f"[BackupScheduler] 下次定时备份: {self.backup_time} "
                f"(等待 {wait_sec / 3600:.1f}h)"
            )
            self._stop_evt.wait(wait_sec)
            if not self._stop_evt.is_set():
                try:
                    path = self._do_backup()
                    self._last_backup_path = str(path)
                    self._rotate()
                    logger.info(f"[BackupScheduler] 定时备份完成: {path.name}")
                except Exception as exc:
                    self._last_error = str(exc)
                    logger.error(f"[BackupScheduler] 定时备份失败: {exc}")

    def _seconds_until_next_run(self) -> float:
        """计算距离下次定时执行的秒数（至少 1 秒）。"""
        try:
            hh, mm = (int(x) for x in self.backup_time.split(":"))
        except Exception:
            hh, mm = 2, 0
        now    = datetime.now()
        target = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if target <= now:
            target += timedelta(days=1)
        return max((target - now).total_seconds(), 1.0)

    # ------------------------------------------------------------------
    # 备份 & 滚动实现
    # ------------------------------------------------------------------

    def _do_backup(self) -> Path:
        bdir = self.backup_dir
        bdir.mkdir(parents=True, exist_ok=True)
        ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
        zip_path = bdir / f"backup_{ts}.zip"

        with zipfile.ZipFile(str(zip_path), "w", zipfile.ZIP_DEFLATED) as zf:
            for src_str, arc_name in _BACKUP_TARGETS:
                src = Path(src_str)
                if not src.exists():
                    logger.debug(f"[BackupScheduler] 跳过不存在路径: {src_str}")
                    continue
                if src.is_file():
                    zf.write(str(src), arc_name)
                elif src.is_dir():
                    for f in src.rglob("*"):
                        if f.is_file():
                            zf.write(str(f), str(f))

        size_mb = zip_path.stat().st_size / 1e6
        logger.info(
            f"[BackupScheduler] 备份打包完成: {zip_path.name} ({size_mb:.1f} MB)"
        )
        return zip_path

    def _rotate(self) -> None:
        """超出 max_backups 数量时删除最旧备份。"""
        backups = sorted(
            self.backup_dir.glob("backup_*.zip"),
            key=lambda p: p.stat().st_mtime,
        )
        while len(backups) > self.max_backups:
            oldest = backups.pop(0)
            try:
                oldest.unlink()
                logger.info(f"[BackupScheduler] 滚动删除: {oldest.name}")
            except OSError as e:
                logger.warning(f"[BackupScheduler] 删除旧备份失败: {e}")


__all__ = ["BackupScheduler"]
