#!/usr/bin/env python3
"""Background capture and atomic encoding for NVR evidence clips."""

from __future__ import annotations

import logging
import queue
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

import numpy as np

if TYPE_CHECKING:
    from yolov8.apps.nvr_clipper import NVRClipper

logger = logging.getLogger(__name__)


@dataclass
class FrameEntry:
    """One immutable-by-convention frame snapshot in the rolling buffer."""

    ts: float
    frame: np.ndarray


@dataclass
class ClipTask:
    """All data required to produce one evidence clip."""

    alert_db_id: Optional[int]
    rule_id: str
    rule_name: str
    triggered_at: float
    pre_frames: list[FrameEntry]
    post_sec: float
    clips_dir: Path
    staging_dir: Path
    fps: int
    on_done: Optional[Callable[[Optional[int], str], None]] = None
    on_error: Optional[Callable[[Optional[int], str], None]] = None
    task_id: str = ""


class ClipWorker(threading.Thread):
    """Capture post-alert frames and atomically publish encoded clips."""

    def __init__(
        self,
        ring_ref: "NVRClipper",
        *,
        queue_maxsize: int,
        submit_timeout_sec: float,
        concurrent_tasks: int,
    ) -> None:
        super().__init__(daemon=True, name="NVRClipWorker")
        self._ring = ring_ref
        self._task_queue: queue.Queue[Optional[ClipTask]] = queue.Queue(
            maxsize=queue_maxsize
        )
        self._submit_timeout_sec = submit_timeout_sec
        self._concurrent_tasks = concurrent_tasks
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._active_lock = threading.Lock()
        self._active_task_count = 0

    def submit(self, task: ClipTask) -> None:
        with self._state_lock:
            if self._stop_event.is_set():
                raise RuntimeError("NVR clip worker is stopping")
            self._task_queue.put(task, timeout=self._submit_timeout_sec)

    def stop(self) -> None:
        with self._state_lock:
            if self._stop_event.is_set():
                return
            self._stop_event.set()
            try:
                self._task_queue.put_nowait(None)
            except queue.Full:
                # The run loop drains queued tasks as failures, then exits.
                pass

    @property
    def is_stopping(self) -> bool:
        return self._stop_event.is_set()

    @property
    def pending_task_count(self) -> int:
        with self._active_lock:
            return self._task_queue.qsize() + self._active_task_count

    def run(self) -> None:
        active: set[Future[None]] = set()
        executor = ThreadPoolExecutor(
            max_workers=self._concurrent_tasks,
            thread_name_prefix="NVRClipTask",
        )
        try:
            while True:
                self._reap_completed(active)
                if self._stop_event.is_set():
                    self._fail_queued_tasks()
                    if not active:
                        break
                    wait(active, timeout=0.05, return_when=FIRST_COMPLETED)
                    continue
                if len(active) >= self._concurrent_tasks:
                    wait(active, timeout=0.05, return_when=FIRST_COMPLETED)
                    continue
                try:
                    task = self._task_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if task is None:
                    continue
                active.add(executor.submit(self._run_task, task))
                self._set_active_count(len(active))
        finally:
            executor.shutdown(wait=True, cancel_futures=False)
            self._set_active_count(0)

    def _run_task(self, task: ClipTask) -> None:
        if self._stop_event.is_set():
            self.notify_error(task, "NVR clip worker stopped before encoding")
            return
        try:
            self._process(task)
        except Exception as exc:
            logger.error("[NVRClipper] 切片处理失败: %s", exc, exc_info=True)
            self.notify_error(task, str(exc))

    def _fail_queued_tasks(self) -> None:
        while True:
            try:
                task = self._task_queue.get_nowait()
            except queue.Empty:
                return
            if task is not None:
                self.notify_error(
                    task,
                    "NVR clip worker stopped before encoding",
                )

    def _reap_completed(self, active: set[Future[None]]) -> None:
        completed = {future for future in active if future.done()}
        if not completed:
            return
        active.difference_update(completed)
        for future in completed:
            try:
                future.result()
            except Exception as exc:
                logger.error(
                    "[NVRClipper] 未处理的切片任务异常: %s",
                    exc,
                    exc_info=True,
                )
        self._set_active_count(len(active))

    def _set_active_count(self, count: int) -> None:
        with self._active_lock:
            self._active_task_count = count

    def _process(self, task: ClipTask) -> None:
        post_deadline = task.triggered_at + task.post_sec
        post_frames: list[FrameEntry] = []

        while time.time() < post_deadline:
            remaining = max(0.0, post_deadline - time.time())
            if self._stop_event.wait(
                min(self._ring.sample_interval_sec, remaining)
            ):
                self.notify_error(
                    task,
                    "NVR clip worker stopped during post capture",
                )
                return
            snapshot = self._ring.latest_frame
            if (
                snapshot
                and snapshot.ts > task.triggered_at
                and (
                    not post_frames
                    or snapshot.ts > post_frames[-1].ts
                )
            ):
                post_frames.append(snapshot)

        if self._stop_event.is_set():
            self.notify_error(task, "NVR clip worker stopped before encoding")
            return

        frames = task.pre_frames + post_frames
        if not frames:
            logger.warning("[NVRClipper] 规则 %s 无有效帧，跳过切片", task.rule_id)
            self.notify_error(task, "No frames were available for evidence clip")
            return

        clip_path, staging_path = self._build_paths(task)
        height, width = frames[0].frame.shape[:2]
        encode_error = self._encode(
            task,
            frames,
            staging_path,
            width,
            height,
        )
        if encode_error is not None:
            self._remove_partial(staging_path)
            self.notify_error(task, encode_error)
            return

        try:
            if not staging_path.is_file() or staging_path.stat().st_size <= 0:
                raise RuntimeError(
                    f"Evidence clip was not created or is empty: {staging_path}"
                )
            if clip_path.exists():
                raise RuntimeError(
                    f"Evidence clip destination already exists: {clip_path}"
                )
            staging_path.replace(clip_path)
        except (OSError, RuntimeError) as exc:
            self._remove_partial(staging_path)
            self.notify_error(task, f"Evidence clip validation failed: {exc}")
            return

        logger.info(
            "[NVRClipper] 取证切片已保存: %s (%s 帧, %.1fs)",
            clip_path,
            len(frames),
            len(frames) / task.fps,
        )
        if task.on_done:
            try:
                task.on_done(task.alert_db_id, str(clip_path))
            except Exception as exc:
                logger.warning("[NVRClipper] on_done 回调失败: %s", exc)

    @staticmethod
    def _build_paths(task: ClipTask) -> tuple[Path, Path]:
        date_str = datetime.fromtimestamp(task.triggered_at).strftime("%Y%m%d")
        timestamp = datetime.fromtimestamp(task.triggered_at).strftime(
            "%H%M%S_%f"
        )
        safe_rule = "".join(
            character if character.isalnum() else "_"
            for character in task.rule_id
        )[:20]
        clip_dir = task.clips_dir / date_str
        clip_dir.mkdir(parents=True, exist_ok=True)
        correlation = (
            str(task.alert_db_id)
            if task.alert_db_id is not None
            else task.task_id
        )
        clip_path = clip_dir / f"{safe_rule}_{timestamp}_{correlation}.mp4"
        if clip_path.exists():
            clip_path = clip_dir / (
                f"{safe_rule}_{timestamp}_{correlation}_{task.task_id}.mp4"
            )
        task.staging_dir.mkdir(parents=True, exist_ok=True)
        staging_path = task.staging_dir / (
            f"{clip_path.stem}.{task.task_id}.part.mp4"
        )
        return clip_path, staging_path

    def _encode(
        self,
        task: ClipTask,
        frames: list[FrameEntry],
        staging_path: Path,
        width: int,
        height: int,
    ) -> Optional[str]:
        writer = None
        error = None
        try:
            import cv2

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                str(staging_path),
                fourcc,
                task.fps,
                (width, height),
            )
            if not writer.isOpened():
                raise RuntimeError(f"无法创建取证视频: {staging_path}")
            for entry in frames:
                if self._stop_event.is_set():
                    raise RuntimeError("NVR clip worker stopped during encoding")
                frame = entry.frame.copy()
                if frame.shape[:2] != (height, width):
                    frame = cv2.resize(
                        frame,
                        (width, height),
                        interpolation=cv2.INTER_LINEAR,
                    )
                self._draw_watermarks(
                    cv2,
                    frame,
                    entry.ts,
                    task.rule_name,
                    width,
                    height,
                )
                writer.write(frame)
        except ImportError:
            error = "cv2 is unavailable; cannot encode evidence clip"
            logger.error("[NVRClipper] %s", error)
        except Exception as exc:
            error = str(exc)
            logger.error("[NVRClipper] 编码 MP4 失败: %s", exc, exc_info=True)
        finally:
            if writer is not None:
                try:
                    writer.release()
                except Exception as exc:
                    error = error or f"VideoWriter release failed: {exc}"
                    logger.debug("[NVRClipper] VideoWriter 释放失败: %s", exc)
        return error

    @staticmethod
    def _draw_watermarks(
        cv2,
        frame: np.ndarray,
        timestamp: float,
        rule_name: str,
        width: int,
        height: int,
    ) -> None:
        timestamp_label = datetime.fromtimestamp(timestamp).strftime(
            "%Y-%m-%d %H:%M:%S.%f"
        )[:-3]
        cv2.putText(
            frame,
            timestamp_label,
            (width - 280, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 200),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"[ALERT] {rule_name}",
            (8, height - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 80, 255),
            1,
            cv2.LINE_AA,
        )

    @staticmethod
    def _remove_partial(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("[NVRClipper] 失败残片清理失败: %s", exc)

    @staticmethod
    def notify_error(task: ClipTask, error: str) -> None:
        if task.on_error is None:
            return
        try:
            task.on_error(task.alert_db_id, str(error))
        except Exception as exc:
            logger.warning("[NVRClipper] on_error 回调失败: %s", exc)


__all__ = ["ClipTask", "ClipWorker", "FrameEntry"]
