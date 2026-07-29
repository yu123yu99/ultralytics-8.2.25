#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/core/nvr_clipper.py — NVR 事故取证视频切片引擎

职责：
  - 维护一个固定容量的滑动帧 RingBuffer（默认缓存最近 10 秒画面）
  - 当报警规则命中时，自动触发"取证切片"任务（后台线程）
  - 切片结果 = 报警前 N 秒 + 报警后 N 秒，保存为 .mp4 文件
  - 切片完成后回调将文件路径写入 AuditLogger.patch_clip_path()

取证文件路径: data/nvr_clips/<日期>/<rule_id>_<timestamp>.mp4

严禁在此模块引入任何 Qt / GUI 依赖。
"""
from __future__ import annotations

import logging
import math
import queue
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Optional

import numpy as np

from yolov8.apps.nvr_clip_worker import (
    ClipTask,
    ClipWorker as _ClipWorker,
    FrameEntry as _FrameEntry,
)

logger = logging.getLogger(__name__)

# ── 常量 ─────────────────────────────────────────────────────────────────────
_DEFAULT_CLIPS_DIR = "data/nvr_clips"
_DEFAULT_PRE_SEC   = 5.0    # 报警前缓存秒数
_DEFAULT_POST_SEC  = 5.0    # 报警后继续录制秒数
_DEFAULT_FPS       = 25     # 切片视频帧率
_DEFAULT_WIDTH     = 640
_DEFAULT_HEIGHT    = 480


# ── 核心引擎 ──────────────────────────────────────────────────────────────────

class NVRClipper:
    """
    NVR 事故取证视频切片引擎（单例友好，线程安全）。

    使用示例::

        clipper = NVRClipper()
        clipper.start()

        # 每帧推理后调用：
        clipper.push_frame(bgr_frame)

        # 报警发生时：
        clipper.trigger_clip(
            alert_db_id=42,
            rule_id="rule_001",
            rule_name="未戴安全帽报警",
            triggered_at=time.time(),
            on_done=lambda aid, path: audit_logger.patch_clip_path(aid, path)
        )
    """

    _instance: Optional["NVRClipper"] = None
    _inst_lock = threading.Lock()

    @classmethod
    def instance(cls, **kwargs) -> "NVRClipper":
        with cls._inst_lock:
            if cls._instance is None:
                cls._instance = cls(**kwargs)
            elif kwargs and not cls._instance._matches_configuration(kwargs):
                if cls._instance.has_live_worker:
                    raise RuntimeError(
                        "Cannot reconfigure a running NVR clipper singleton"
                    )
                cls._instance = cls(**kwargs)
            return cls._instance

    @classmethod
    def existing_instance(cls) -> Optional["NVRClipper"]:
        """Return the existing singleton without creating background resources."""
        with cls._inst_lock:
            return cls._instance

    @classmethod
    def instance_from_config(cls, cfg: Any = None) -> "NVRClipper":
        """Create the production singleton from the unified configuration."""
        if cfg is None:
            from yolov8.utils.common.env_config import get_config_manager

            cfg = get_config_manager()
        return cls.instance(
            pre_sec=float(cfg.get("nvr.pre_sec")),
            post_sec=float(cfg.get("nvr.post_sec")),
            fps=int(cfg.get("nvr.fps")),
            clips_dir=str(cfg.get("nvr.clip_dir")),
            max_buffer_frames=int(cfg.get("nvr.max_buffer_frames")),
            worker_join_timeout_sec=float(
                cfg.get("nvr.worker_join_timeout_sec")
            ),
            sample_interval_sec=float(cfg.get("nvr.sample_interval_sec")),
            task_queue_maxsize=int(cfg.get("nvr.task_queue_maxsize")),
            task_submit_timeout_sec=float(
                cfg.get("nvr.task_submit_timeout_sec")
            ),
            staging_dirname=str(cfg.get("nvr.staging_dirname")),
            staging_max_age_sec=float(
                cfg.get("nvr.staging_max_age_sec")
            ),
            concurrent_clip_tasks=int(
                cfg.get("nvr.concurrent_clip_tasks")
            ),
        )

    def __init__(
        self,
        pre_sec: float = _DEFAULT_PRE_SEC,
        post_sec: float = _DEFAULT_POST_SEC,
        fps: int = _DEFAULT_FPS,
        clips_dir: str = _DEFAULT_CLIPS_DIR,
        max_buffer_frames: int = 500,
        worker_join_timeout_sec: float = 5.0,
        sample_interval_sec: float = 0.04,
        task_queue_maxsize: int = 128,
        task_submit_timeout_sec: float = 0.1,
        staging_dirname: str = ".staging",
        staging_max_age_sec: float = 86400.0,
        concurrent_clip_tasks: int = 4,
    ) -> None:
        self._pre_sec = self._validate_float("pre_sec", pre_sec, minimum=0.0)
        self._post_sec = self._validate_float("post_sec", post_sec, minimum=0.0)
        self._fps = self._validate_int("fps", fps, minimum=1)
        max_buffer_frames = self._validate_int(
            "max_buffer_frames",
            max_buffer_frames,
            minimum=1,
        )
        self._configured_max_buffer_frames = max_buffer_frames
        self._worker_join_timeout_sec = self._validate_float(
            "worker_join_timeout_sec",
            worker_join_timeout_sec,
            minimum=0.0,
            inclusive=False,
        )
        self._sample_interval_sec = self._validate_float(
            "sample_interval_sec",
            sample_interval_sec,
            minimum=0.0,
            inclusive=False,
        )
        self._task_queue_maxsize = self._validate_int(
            "task_queue_maxsize",
            task_queue_maxsize,
            minimum=1,
        )
        self._task_submit_timeout_sec = self._validate_float(
            "task_submit_timeout_sec",
            task_submit_timeout_sec,
            minimum=0.0,
        )
        self._staging_max_age_sec = self._validate_float(
            "staging_max_age_sec",
            staging_max_age_sec,
            minimum=0.0,
            inclusive=False,
        )
        self._staging_dirname = self._validate_staging_dirname(staging_dirname)
        self._concurrent_clip_tasks = self._validate_int(
            "concurrent_clip_tasks",
            concurrent_clip_tasks,
            minimum=1,
        )
        clips_dir_text = str(clips_dir).strip()
        if not clips_dir_text:
            raise ValueError("clips_dir must not be empty")
        self._clips_dir = Path(clips_dir_text).expanduser().resolve()
        self._clips_dir.mkdir(parents=True, exist_ok=True)
        self._staging_dir = self._clips_dir / self._staging_dirname

        max_buf = max(
            max_buffer_frames,
            math.ceil((self._pre_sec + self._post_sec) * self._fps * 1.5),
        )
        self._ring: Deque[_FrameEntry] = deque(maxlen=max_buf)
        self._ring_lock = threading.Lock()

        self._worker: Optional[_ClipWorker] = None
        self._lifecycle_lock = threading.Lock()
        self._enabled = True

    @staticmethod
    def _validate_float(
        name: str,
        value: Any,
        *,
        minimum: float,
        inclusive: bool = True,
    ) -> float:
        try:
            converted = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a finite number") from exc
        if not math.isfinite(converted):
            raise ValueError(f"{name} must be a finite number")
        valid = converted >= minimum if inclusive else converted > minimum
        if not valid:
            relation = "at least" if inclusive else "greater than"
            raise ValueError(f"{name} must be {relation} {minimum}")
        return converted

    @staticmethod
    def _validate_int(name: str, value: Any, *, minimum: int) -> int:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be an integer")
        try:
            converted = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an integer") from exc
        if converted != value or converted < minimum:
            raise ValueError(f"{name} must be an integer of at least {minimum}")
        return converted

    @staticmethod
    def _validate_staging_dirname(value: Any) -> str:
        name = str(value).strip()
        path = Path(name)
        if (
            not name
            or name in {".", ".."}
            or path.is_absolute()
            or len(path.parts) != 1
        ):
            raise ValueError("staging_dirname must be one relative directory name")
        return name

    def _matches_configuration(self, requested: dict[str, Any]) -> bool:
        current: dict[str, Any] = {
            "pre_sec": self._pre_sec,
            "post_sec": self._post_sec,
            "fps": self._fps,
            "clips_dir": self._clips_dir,
            "max_buffer_frames": self._configured_max_buffer_frames,
            "worker_join_timeout_sec": self._worker_join_timeout_sec,
            "sample_interval_sec": self._sample_interval_sec,
            "task_queue_maxsize": self._task_queue_maxsize,
            "task_submit_timeout_sec": self._task_submit_timeout_sec,
            "staging_dirname": self._staging_dirname,
            "staging_max_age_sec": self._staging_max_age_sec,
            "concurrent_clip_tasks": self._concurrent_clip_tasks,
        }
        for key, value in requested.items():
            if key == "clips_dir":
                value = Path(str(value)).expanduser().resolve()
            elif key in {"fps", "max_buffer_frames", "task_queue_maxsize"}:
                value = int(value)
            elif key != "staging_dirname":
                value = float(value)
            if current.get(key) != value:
                return False
        return True

    def _cleanup_stale_staging_files(self) -> None:
        if not self._staging_dir.is_dir():
            return
        cutoff = time.time() - self._staging_max_age_sec
        for path in self._staging_dir.glob("*.part.mp4"):
            try:
                if path.is_file() and path.stat().st_mtime < cutoff:
                    path.unlink()
                    logger.info("[NVRClipper] 已清理过期暂存文件: %s", path.name)
            except OSError as exc:
                logger.warning("[NVRClipper] 暂存文件清理失败 %s: %s", path, exc)

    def start(self) -> None:
        """启动后台切片工作线程。"""
        with self._lifecycle_lock:
            if self._worker is not None and self._worker.is_alive():
                if self._worker.is_stopping:
                    raise RuntimeError("NVR clip worker is still stopping")
                return
            self._cleanup_stale_staging_files()
            self._worker = _ClipWorker(
                ring_ref=self,
                queue_maxsize=self._task_queue_maxsize,
                submit_timeout_sec=self._task_submit_timeout_sec,
                concurrent_tasks=self._concurrent_clip_tasks,
            )
            self._worker.start()
        logger.info(f"[NVRClipper] 启动 (pre={self._pre_sec}s, post={self._post_sec}s, clips→{self._clips_dir})")

    def stop(self) -> bool:
        """优雅关闭并等待后台线程退出。"""
        with self._lifecycle_lock:
            worker = self._worker
        if worker is None:
            return True

        worker.stop()
        if threading.current_thread() is not worker:
            worker.join(timeout=self._worker_join_timeout_sec)
        stopped = not worker.is_alive()
        if stopped:
            with self._lifecycle_lock:
                if self._worker is worker:
                    self._worker = None
            with self._ring_lock:
                self._ring.clear()
        else:
            logger.warning("[NVRClipper] 后台线程未在 %.2fs 内退出", self._worker_join_timeout_sec)
        return stopped

    def push_frame(self, frame: np.ndarray) -> None:
        """
        推入最新一帧（每帧推理后调用）。
        frame: BGR np.ndarray (H, W, 3)
        """
        if not self._enabled:
            return
        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.size == 0
        ):
            raise ValueError("NVR frame must be a non-empty BGR ndarray")
        if frame.dtype != np.uint8:
            raise ValueError("NVR frame must use uint8 pixel data")

        self.start()
        entry = _FrameEntry(ts=time.time(), frame=frame.copy())
        with self._ring_lock:
            if (
                self._ring
                and entry.ts - self._ring[-1].ts < self._sample_interval_sec
            ):
                self._ring[-1] = entry
            else:
                self._ring.append(entry)

    @property
    def latest_frame(self) -> Optional[_FrameEntry]:
        with self._ring_lock:
            return self._ring[-1] if self._ring else None

    def trigger_clip(
        self,
        alert_db_id: Optional[int],
        rule_id: str,
        rule_name: str,
        triggered_at: float,
        on_done: Optional[Callable[[Optional[int], str], None]] = None,
        on_error: Optional[Callable[[Optional[int], str], None]] = None,
    ) -> bool:
        """
        触发取证切片（非阻塞，后台执行）。

        Args:
            alert_db_id:   audit_logger 中的报警事件行 ID（用于事后回写录像路径）
            rule_id:       规则 ID
            rule_name:     规则名称（用于水印）
            triggered_at:  报警时间戳
            on_done:       切片完成回调 fn(alert_db_id, clip_path)
            on_error:      切片失败回调 fn(alert_db_id, error)
        """
        if not self._enabled:
            if on_error is not None:
                try:
                    on_error(alert_db_id, "NVR clipper is disabled")
                except Exception as exc:
                    logger.warning("[NVRClipper] on_error 回调失败: %s", exc)
            return False

        rule_id = str(rule_id).strip()
        rule_name = str(rule_name).strip()
        if not rule_id:
            raise ValueError("rule_id must not be empty")
        if not rule_name:
            raise ValueError("rule_name must not be empty")
        triggered_at = self._validate_float(
            "triggered_at",
            triggered_at,
            minimum=0.0,
            inclusive=False,
        )
        if alert_db_id is not None and (
            isinstance(alert_db_id, bool) or not isinstance(alert_db_id, int)
        ):
            raise TypeError("alert_db_id must be an integer or None")
        if on_done is not None and not callable(on_done):
            raise TypeError("on_done must be callable")
        if on_error is not None and not callable(on_error):
            raise TypeError("on_error must be callable")

        self.start()

        # 快照当前 RingBuffer 中的报警前帧
        cutoff = triggered_at - self._pre_sec
        with self._ring_lock:
            pre_frames = [
                entry
                for entry in self._ring
                if cutoff <= entry.ts <= triggered_at
            ]

        task = ClipTask(
            alert_db_id=alert_db_id,
            rule_id=rule_id,
            rule_name=rule_name,
            triggered_at=triggered_at,
            pre_frames=pre_frames,
            post_sec=self._post_sec,
            clips_dir=self._clips_dir,
            staging_dir=self._staging_dir,
            fps=self._fps,
            on_done=on_done,
            on_error=on_error,
            task_id=uuid.uuid4().hex[:12],
        )
        with self._lifecycle_lock:
            worker = self._worker
        if worker is None:
            raise RuntimeError("NVR clip worker failed to start")
        try:
            worker.submit(task)
        except queue.Full:
            error = "NVR clip task queue is full"
            logger.error("[NVRClipper] %s: rule=%s", error, rule_id)
            _ClipWorker.notify_error(task, error)
            return False
        except RuntimeError as exc:
            _ClipWorker.notify_error(task, str(exc))
            return False
        logger.info(
            f"[NVRClipper] 取证切片任务已提交: rule={rule_id} "
            f"pre_frames={len(pre_frames)}"
        )
        return True

    def set_enabled(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be boolean")
        self._enabled = enabled

    @property
    def buffer_size(self) -> int:
        with self._ring_lock:
            return len(self._ring)

    @property
    def clips_dir(self) -> Path:
        return self._clips_dir

    @property
    def sample_interval_sec(self) -> float:
        return self._sample_interval_sec

    @property
    def pending_task_count(self) -> int:
        with self._lifecycle_lock:
            worker = self._worker
            if worker is None:
                return 0
            return worker.pending_task_count

    @property
    def is_running(self) -> bool:
        with self._lifecycle_lock:
            return bool(
                self._worker is not None
                and self._worker.is_alive()
                and not self._worker.is_stopping
            )

    @property
    def has_live_worker(self) -> bool:
        with self._lifecycle_lock:
            return bool(
                self._worker is not None
                and self._worker.is_alive()
            )


__all__ = ["NVRClipper"]
