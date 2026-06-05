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
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Deque, List, Optional, Tuple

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
        self._running = True

    def submit(self, task: ClipTask) -> None:
        self._task_queue.put(task)

    def stop(self) -> None:
        self._running = False
        self._task_queue.put(None)  # 哨兵

    def run(self) -> None:
        while self._running:
            task = self._task_queue.get()
            if task is None:
                break
            try:
                self._process(task)
            except Exception as exc:
                logger.error(f"[NVRClipper] 切片处理失败: {exc}", exc_info=True)

    def _process(self, task: ClipTask) -> None:
        """等待 post_sec 后合并帧，编码输出 MP4。"""
        # 采样报警后的帧
        post_deadline = task.triggered_at + task.post_sec
        post_frames: List[_FrameEntry] = []

        while time.time() < post_deadline:
            time.sleep(0.04)   # ~25fps 节拍采样
            snap = self._ring.latest_frame
            if snap and (not post_frames or snap.ts > post_frames[-1].ts):
                post_frames.append(snap)

        all_frames = task.pre_frames + post_frames
        if not all_frames:
            logger.warning(f"[NVRClipper] 规则 {task.rule_id} 无有效帧，跳过切片")
            return

        # 构建输出路径
        date_str = datetime.fromtimestamp(task.triggered_at).strftime("%Y%m%d")
        ts_str   = datetime.fromtimestamp(task.triggered_at).strftime("%H%M%S")
        safe_rule = "".join(c if c.isalnum() else "_" for c in task.rule_id)[:20]
        clip_dir  = task.clips_dir / date_str
        clip_dir.mkdir(parents=True, exist_ok=True)
        clip_path = clip_dir / f"{safe_rule}_{ts_str}.mp4"

        # 探测帧尺寸
        h, w = all_frames[0].frame.shape[:2]

        try:
            import cv2
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(clip_path), fourcc, task.fps, (w, h))
            for entry in all_frames:
                frame = entry.frame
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
            writer.release()

            logger.info(
                f"[NVRClipper] 取证切片已保存: {clip_path} "
                f"({len(all_frames)} 帧, {len(all_frames)/task.fps:.1f}s)"
            )

            # 回调写路径
            if task.on_done and task.alert_db_id is not None:
                try:
                    task.on_done(task.alert_db_id, str(clip_path))
                except Exception as cb_exc:
                    logger.warning(f"[NVRClipper] on_done 回调失败: {cb_exc}")

        except ImportError:
            logger.error("[NVRClipper] cv2 不可用，无法编码 MP4")
        except Exception as exc:
            logger.error(f"[NVRClipper] 编码 MP4 失败: {exc}", exc_info=True)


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

    def __init__(
        self,
        pre_sec: float = _DEFAULT_PRE_SEC,
        post_sec: float = _DEFAULT_POST_SEC,
        fps: int = _DEFAULT_FPS,
        clips_dir: str = _DEFAULT_CLIPS_DIR,
        max_buffer_frames: int = 500,
    ) -> None:
        self._pre_sec  = pre_sec
        self._post_sec = post_sec
        self._fps      = fps
        self._clips_dir = Path(clips_dir)
        self._clips_dir.mkdir(parents=True, exist_ok=True)

        max_buf = max(max_buffer_frames, int((pre_sec + post_sec) * fps * 1.5))
        self._ring: Deque[_FrameEntry] = deque(maxlen=max_buf)
        self._ring_lock = threading.Lock()

        self._worker = _ClipWorker(ring_ref=self)
        self._enabled = True

    def start(self) -> None:
        """启动后台切片工作线程。"""
        if not self._worker.is_alive():
            self._worker.start()
            logger.info(f"[NVRClipper] 启动 (pre={self._pre_sec}s, post={self._post_sec}s, clips→{self._clips_dir})")

    def stop(self) -> None:
        """优雅关闭。"""
        self._worker.stop()

    def push_frame(self, frame: np.ndarray) -> None:
        """
        推入最新一帧（每帧推理后调用）。
        frame: BGR np.ndarray (H, W, 3)
        """
        if not self._enabled:
            return
        entry = _FrameEntry(ts=time.time(), frame=frame.copy())
        with self._ring_lock:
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
    ) -> None:
        """
        触发取证切片（非阻塞，后台执行）。

        Args:
            alert_db_id:   audit_logger 中的报警事件行 ID（用于事后回写录像路径）
            rule_id:       规则 ID
            rule_name:     规则名称（用于水印）
            triggered_at:  报警时间戳
            on_done:       切片完成回调 fn(alert_db_id, clip_path)
        """
        if not self._enabled:
            return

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
        )
        self._worker.submit(task)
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


__all__ = ["NVRClipper"]
