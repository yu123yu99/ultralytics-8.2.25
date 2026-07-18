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
import queue
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Deque, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ── 常量 ─────────────────────────────────────────────────────────────────────
_DEFAULT_CLIPS_DIR = "data/nvr_clips"
_DEFAULT_PRE_SEC   = 5.0    # 报警前缓存秒数
_DEFAULT_POST_SEC  = 5.0    # 报警后继续录制秒数
_DEFAULT_FPS       = 25     # 切片视频帧率
_DEFAULT_WIDTH     = 640
_DEFAULT_HEIGHT    = 480


# ── 帧数据结构 ─────────────────────────────────────────────────────────────────

@dataclass
class _FrameEntry:
    ts: float          # UNIX 时间戳
    frame: np.ndarray  # BGR 帧 (H, W, 3)


# ── 切片任务 ──────────────────────────────────────────────────────────────────

@dataclass
class ClipTask:
    """一个待执行的取证切片任务。"""
    alert_db_id: Optional[int]   # audit_logger 中的报警 ID（用于回写路径）
    rule_id: str
    rule_name: str
    triggered_at: float
    pre_frames: List[_FrameEntry]          # 已捕获的报警前帧列表
    post_sec: float                        # 还需要继续录制多少秒（报警后段）
    clips_dir: Path
    fps: int
    on_done: Optional[Callable[[int, str], None]] = None  # (alert_db_id, clip_path)
    on_error: Optional[Callable[[Optional[int], str], None]] = None
    task_id: str = ""


# ── 后台切片工作线程 ───────────────────────────────────────────────────────────

class _ClipWorker(threading.Thread):
    """
    消费 ClipTask 队列的后台线程。

    每个 ClipTask 到来时：
      1. 等待 post_sec 秒，同时从共享 RingBuffer 继续采样报警后帧
      2. 将 pre_frames + post_frames 编码为 mp4
      3. 调用 on_done 回调通知 AuditLogger 更新路径
    """

    def __init__(self, ring_ref: "NVRClipper") -> None:
        super().__init__(daemon=True, name="NVRClipWorker")
        self._ring = ring_ref
        self._task_queue: queue.Queue[Optional[ClipTask]] = queue.Queue()
        self._stop_event = threading.Event()

    def submit(self, task: ClipTask) -> None:
        if self._stop_event.is_set():
            raise RuntimeError("NVR clip worker is stopping")
        self._task_queue.put(task)

    def stop(self) -> None:
        self._stop_event.set()
        self._task_queue.put(None)  # 哨兵

    @property
    def is_stopping(self) -> bool:
        return self._stop_event.is_set()

    def run(self) -> None:
        while True:
            task = self._task_queue.get()
            if task is None:
                break
            if self._stop_event.is_set():
                self._notify_error(task, "NVR clip worker stopped before encoding")
                continue
            try:
                self._process(task)
            except Exception as exc:
                logger.error(f"[NVRClipper] 切片处理失败: {exc}", exc_info=True)
                self._notify_error(task, str(exc))

    def _process(self, task: ClipTask) -> None:
        """等待 post_sec 后合并帧，编码输出 MP4。"""
        # 采样报警后的帧
        post_deadline = task.triggered_at + task.post_sec
        post_frames: List[_FrameEntry] = []

        while time.time() < post_deadline:
            remaining = max(0.0, post_deadline - time.time())
            if self._stop_event.wait(min(self._ring.sample_interval_sec, remaining)):
                self._notify_error(task, "NVR clip worker stopped during post capture")
                return
            snap = self._ring.latest_frame
            if snap and (not post_frames or snap.ts > post_frames[-1].ts):
                post_frames.append(snap)

        if self._stop_event.is_set():
            self._notify_error(task, "NVR clip worker stopped before encoding")
            return

        all_frames = task.pre_frames + post_frames
        if not all_frames:
            logger.warning(f"[NVRClipper] 规则 {task.rule_id} 无有效帧，跳过切片")
            self._notify_error(task, "No frames were available for evidence clip")
            return

        # 构建输出路径
        date_str = datetime.fromtimestamp(task.triggered_at).strftime("%Y%m%d")
        ts_str   = datetime.fromtimestamp(task.triggered_at).strftime("%H%M%S_%f")
        safe_rule = "".join(c if c.isalnum() else "_" for c in task.rule_id)[:20]
        clip_dir  = task.clips_dir / date_str
        clip_dir.mkdir(parents=True, exist_ok=True)
        correlation = str(task.alert_db_id) if task.alert_db_id is not None else task.task_id
        clip_path = clip_dir / f"{safe_rule}_{ts_str}_{correlation}.mp4"

        # 探测帧尺寸
        h, w = all_frames[0].frame.shape[:2]

        writer = None
        encode_error = None
        try:
            import cv2
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(clip_path), fourcc, task.fps, (w, h))
            if not writer.isOpened():
                raise RuntimeError(f"无法创建取证视频: {clip_path}")
            for entry in all_frames:
                if self._stop_event.is_set():
                    raise RuntimeError("NVR clip worker stopped during encoding")
                frame = entry.frame.copy()
                if frame.shape[:2] != (h, w):
                    frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
                # 在右上角叠加时间水印
                ts_label = datetime.fromtimestamp(entry.ts).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                cv2.putText(
                    frame, ts_label,
                    (w - 280, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 255, 200), 1, cv2.LINE_AA,
                )
                # 叠加规则名水印（左下角）
                cv2.putText(
                    frame, f"[ALERT] {task.rule_name}",
                    (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 80, 255), 1, cv2.LINE_AA,
                )
                writer.write(frame)
        except ImportError:
            encode_error = "cv2 is unavailable; cannot encode evidence clip"
            logger.error("[NVRClipper] %s", encode_error)
        except Exception as exc:
            encode_error = str(exc)
            logger.error(f"[NVRClipper] 编码 MP4 失败: {exc}", exc_info=True)
        finally:
            if writer is not None:
                try:
                    writer.release()
                except Exception as exc:
                    encode_error = encode_error or f"VideoWriter release failed: {exc}"
                    logger.debug("[NVRClipper] VideoWriter 释放失败: %s", exc)

        if encode_error is not None:
            try:
                clip_path.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("[NVRClipper] 失败残片清理失败: %s", exc)
            self._notify_error(task, encode_error)
            return

        try:
            if not clip_path.is_file() or clip_path.stat().st_size <= 0:
                raise RuntimeError(f"Evidence clip was not created or is empty: {clip_path}")
        except (OSError, RuntimeError) as exc:
            try:
                clip_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._notify_error(task, f"Evidence clip validation failed: {exc}")
            return

        logger.info(
            f"[NVRClipper] 取证切片已保存: {clip_path} "
            f"({len(all_frames)} 帧, {len(all_frames)/task.fps:.1f}s)"
        )
        if task.on_done and task.alert_db_id is not None:
            try:
                task.on_done(task.alert_db_id, str(clip_path))
            except Exception as cb_exc:
                logger.warning(f"[NVRClipper] on_done 回调失败: {cb_exc}")

    @staticmethod
    def _notify_error(task: ClipTask, error: str) -> None:
        if task.on_error is None:
            return
        try:
            task.on_error(task.alert_db_id, str(error))
        except Exception as callback_error:
            logger.warning("[NVRClipper] on_error 回调失败: %s", callback_error)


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
    ) -> None:
        self._pre_sec  = pre_sec
        self._post_sec = post_sec
        self._fps      = fps
        self._clips_dir = Path(clips_dir)
        self._clips_dir.mkdir(parents=True, exist_ok=True)
        self._worker_join_timeout_sec = max(0.0, float(worker_join_timeout_sec))
        self._sample_interval_sec = max(0.001, float(sample_interval_sec))

        max_buf = max(max_buffer_frames, int((pre_sec + post_sec) * fps * 1.5))
        self._ring: Deque[_FrameEntry] = deque(maxlen=max_buf)
        self._ring_lock = threading.Lock()

        self._worker: Optional[_ClipWorker] = None
        self._lifecycle_lock = threading.Lock()
        self._enabled = True

    def start(self) -> None:
        """启动后台切片工作线程。"""
        with self._lifecycle_lock:
            if self._worker is not None and self._worker.is_alive():
                if self._worker.is_stopping:
                    raise RuntimeError("NVR clip worker is still stopping")
                return
            self._worker = _ClipWorker(ring_ref=self)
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
        on_done: Optional[Callable[[int, str], None]] = None,
        on_error: Optional[Callable[[Optional[int], str], None]] = None,
    ) -> None:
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
                on_error(alert_db_id, "NVR clipper is disabled")
            return

        self.start()

        # 快照当前 RingBuffer 中的报警前帧
        cutoff = triggered_at - self._pre_sec
        with self._ring_lock:
            pre_frames = [e for e in self._ring if e.ts >= cutoff]

        task = ClipTask(
            alert_db_id=alert_db_id,
            rule_id=rule_id,
            rule_name=rule_name,
            triggered_at=triggered_at,
            pre_frames=pre_frames,
            post_sec=self._post_sec,
            clips_dir=self._clips_dir,
            fps=self._fps,
            on_done=on_done,
            on_error=on_error,
            task_id=uuid.uuid4().hex[:12],
        )
        with self._lifecycle_lock:
            worker = self._worker
        if worker is None:
            raise RuntimeError("NVR clip worker failed to start")
        worker.submit(task)
        logger.info(
            f"[NVRClipper] 取证切片任务已提交: rule={rule_id} "
            f"pre_frames={len(pre_frames)}"
        )

    def set_enabled(self, enabled: bool) -> None:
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
    def is_running(self) -> bool:
        with self._lifecycle_lock:
            return bool(
                self._worker is not None
                and self._worker.is_alive()
                and not self._worker.is_stopping
            )


__all__ = ["NVRClipper"]
