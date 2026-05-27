#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RTSP 多路流调度管理器 (RTSPStreamManager)
由核心业务层维护 — 严禁引入任何 GUI/Qt 依赖

职责：
  - 统一管理多路 RTSP / 文件 / 摄像头流的生命周期
  - 逐帧解码并放入帧缓冲队列（最新帧覆盖旧帧，永不阻塞）
  - 提供最新帧的 numpy 数组接口，供推理模块轮询
  - 支持动态增删视频流（热插拔）
  - 支持 GPU 硬解码（CUDA VideoCapture backend，可选）
  - 量产级看门狗：断线后无限指数退避重连，最长等待 60s/次

重连策略（Exponential Back-off with Jitter）:
  第 1 次失败 → 等 2s  重试
  第 2 次失败 → 等 4s  重试
  第 3 次失败 → 等 8s  重试
  ...
  第 N 次失败 → 等 min(2^N, 60)s 重试
  连接成功后计数器归零
"""
from __future__ import annotations

import logging
import math
import os
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# 夸贸隺负首个重连间隔（秒）和最长间隔
_BACKOFF_BASE_SEC = 2.0
_BACKOFF_MAX_SEC  = 60.0
_DEFAULT_CAPTURE_BUFFER_SIZE = 2


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class StreamInfo:
    """单路视频流元信息与状态。"""
    channel_id: str
    source: str                 # 摄像头索引(int) / rtsp:// / 文件路径
    label: str = ""
    fps_target: float = 25.0   # 捕获帧率上限
    gpu_decode: bool = False    # 是否尝试 CUDA 硬解码

    # 运行时字段（不参与初始化）
    is_running:      bool  = field(default=False, init=False, repr=False)
    is_reconnecting: bool  = field(default=False, init=False, repr=False)
    actual_fps:      float = field(default=0.0,   init=False, repr=False)
    drop_count:      int   = field(default=0,     init=False, repr=False)
    reconnect_count: int   = field(default=0,     init=False, repr=False)  # 累计重连次数
    retry_in_sec:    float = field(default=0.0,   init=False, repr=False)  # 下次重连倒计时
    error_msg:       str   = field(default="",    init=False, repr=False)
    frame_count:     int   = field(default=0,     init=False, repr=False)
    last_frame_ts:   float = field(default=0.0,   init=False, repr=False)
    _thread: Optional[threading.Thread] = field(default=None, init=False, repr=False)
    _frame:  Optional[np.ndarray]       = field(default=None, init=False, repr=False)
    _lock:   threading.Lock  = field(default_factory=threading.Lock, init=False, repr=False)
    _stop_evt: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    # 重连事件回调：fn(channel_id, attempt, wait_sec)
    _on_reconnect: Optional[Callable] = field(default=None, init=False, repr=False)

    def get_latest_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def _put_frame(self, frame: np.ndarray) -> None:
        with self._lock:
            self._frame = frame
            self.frame_count += 1
            self.last_frame_ts = time.monotonic()


# ---------------------------------------------------------------------------
# 流管理器
# ---------------------------------------------------------------------------

class RTSPStreamManager:
    """
    RTSP / 摄像头 / 文件视频流统一调度管理器。

    使用示例::

        mgr = RTSPStreamManager()
        mgr.add_stream("cam0", "rtsp://admin:pass@192.168.1.100/stream",
                       label="厂区东门", fps_target=15)
        mgr.add_stream("cam1", 0, label="本地摄像头")
        mgr.start_all()

        # 每帧推理时：
        frame = mgr.get_frame("cam0")
        if frame is not None:
            results = yolo_model.predict(frame)
    """

    def __init__(self, cfg=None) -> None:
        self._cfg = cfg
        self._streams: Dict[str, StreamInfo] = {}
        self._global_lock = threading.Lock()

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def add_stream(
        self,
        channel_id: str,
        source,
        label: str = "",
        fps_target: float = 25.0,
        gpu_decode: bool = False,
    ) -> StreamInfo:
        """注册一路新视频流（不立即开始捕获）。"""
        info = StreamInfo(
            channel_id=channel_id,
            source=str(source),
            label=label or channel_id,
            fps_target=fps_target,
            gpu_decode=gpu_decode,
        )
        with self._global_lock:
            self._streams[channel_id] = info
        logger.info(f"[RTSPMgr] 注册流: {channel_id} → {source}")
        return info

    def remove_stream(self, channel_id: str) -> None:
        """停止并移除一路视频流。"""
        self.stop_stream(channel_id)
        with self._global_lock:
            self._streams.pop(channel_id, None)

    def start_stream(self, channel_id: str) -> bool:
        """启动指定流的后台捕获线程。"""
        info = self._get(channel_id)
        if info is None or info.is_running:
            return False
        info._stop_evt.clear()
        info._thread = threading.Thread(
            target=self._capture_loop,
            args=(info,),
            daemon=True,
            name=f"rtsp-{channel_id}",
        )
        info.is_running = True
        info._thread.start()
        logger.info(f"[RTSPMgr] 启动捕获: {channel_id}")
        return True

    def stop_stream(self, channel_id: str) -> None:
        """停止指定流。"""
        info = self._get(channel_id)
        if info and info.is_running:
            info._stop_evt.set()
            if info._thread:
                info._thread.join(timeout=4)
            info.is_running = False
            logger.info(f"[RTSPMgr] 停止捕获: {channel_id}")

    def start_all(self) -> None:
        with self._global_lock:
            ids = list(self._streams.keys())
        for cid in ids:
            self.start_stream(cid)

    def stop_all(self) -> None:
        with self._global_lock:
            ids = list(self._streams.keys())
        for cid in ids:
            self.stop_stream(cid)

    def get_frame(self, channel_id: str) -> Optional[np.ndarray]:
        """获取当前最新帧（非阻塞，可能返回 None）。"""
        info = self._get(channel_id)
        return info.get_latest_frame() if info else None

    def get_all_channels(self) -> Dict[str, StreamInfo]:
        with self._global_lock:
            return dict(self._streams)

    def get_status(self) -> list:
        """返回所有通道的状态列表（用于 GUI 刷新，含重连状态）。"""
        result = []
        with self._global_lock:
            for info in self._streams.values():
                result.append({
                    "channel_id":      info.channel_id,
                    "label":           info.label,
                    "source":          info.source,
                    "is_running":      info.is_running,
                    "is_reconnecting": info.is_reconnecting,
                    "actual_fps":      round(info.actual_fps, 1),
                    "drop_count":      info.drop_count,
                    "reconnect_count": info.reconnect_count,
                    "retry_in_sec":    round(info.retry_in_sec, 1),
                    "error_msg":       info.error_msg,
                    "frame_count":     info.frame_count,
                    "last_frame_age_sec": (
                        round(time.monotonic() - info.last_frame_ts, 1)
                        if info.last_frame_ts
                        else None
                    ),
                })
        return result

    def register_reconnect_callback(
        self, channel_id: str, fn: Callable
    ) -> None:
        """注册重连事件回调 fn(channel_id, attempt, wait_sec)，用于 GUI 承论刷新。"""
        info = self._get(channel_id)
        if info:
            info._on_reconnect = fn

    # ------------------------------------------------------------------
    # 后台捕获循环
    # ------------------------------------------------------------------

    def _capture_loop(self, info: StreamInfo) -> None:
        """
        后台线程：持续读帧并更新 info._frame。

        重连策略：无限指数退避 + Jitter。
        只有收到 stop 信号才最终退出。
        """
        src = info.source
        try:
            if src.isdigit():
                src = int(src)
        except (AttributeError, ValueError):
            pass

        attempt = 0   # 连续失败次数（连接成功后归零）

        while not info._stop_evt.is_set():
            # ── 指数退避等待 ────────────────────────────────────────────────
            if attempt > 0:
                wait = min(_BACKOFF_BASE_SEC * (2 ** (attempt - 1)), _BACKOFF_MAX_SEC)
                # 加入最多 20% Jitter，防止多路摄像头同时冲击网络
                jitter = wait * random.uniform(0, 0.2)
                wait   = round(wait + jitter, 1)
                info.is_reconnecting = True
                info.retry_in_sec    = wait
                logger.warning(
                    f"[RTSPMgr] {info.channel_id} 第 {attempt} 次重连，"
                    f"等待 {wait:.1f}s…"
                )
                if info._on_reconnect:
                    try:
                        info._on_reconnect(info.channel_id, attempt, wait)
                    except Exception:
                        pass

                # 分段睡眠，每 0.5s 检查停止信号
                deadline = time.monotonic() + wait
                while time.monotonic() < deadline and not info._stop_evt.is_set():
                    info.retry_in_sec = max(0.0, deadline - time.monotonic())
                    time.sleep(0.5)

                if info._stop_evt.is_set():
                    break

            # ── 尝试建立连接 ────────────────────────────────────────────────
            cap = self._open_capture(src, info.gpu_decode)
            if cap is None or not cap.isOpened():
                info.error_msg = f"无法打开流: {info.source}"
                logger.error(f"[RTSPMgr] {info.error_msg} (attempt {attempt + 1})")
                attempt += 1
                info.reconnect_count += 1
                continue

            # ── 连接成功，进入读帧主循环 ────────────────────────────────────
            if attempt > 0:
                logger.info(
                    f"[RTSPMgr] {info.channel_id} 重连成功！"
                    f"（累计重连 {info.reconnect_count} 次）"
                )
            attempt              = 0
            info.is_reconnecting = False
            info.retry_in_sec    = 0.0
            info.error_msg       = ""

            disconnect_timeout = 2.0
            if self._cfg:
                try:
                    disconnect_timeout = float(self._cfg.get("inference.rtsp_disconnect_timeout_sec", 2.0))
                except Exception:
                    pass

            interval        = 1.0 / max(info.fps_target, 1.0)
            frame_count     = 0
            t_start         = time.monotonic()
            fail_start_time = None

            try:
                while not info._stop_evt.is_set():
                    t0 = time.monotonic()
                    ret, frame = cap.read()

                    if not ret:
                        info.drop_count  += 1
                        if fail_start_time is None:
                            fail_start_time = time.monotonic()

                        elapsed_fail = time.monotonic() - fail_start_time
                        if elapsed_fail >= disconnect_timeout:
                            logger.warning(
                                f"[RTSPMgr] {info.channel_id} 连续 {elapsed_fail:.1f}s 未获取到帧，"
                                f"判定流断裂，重新连接"
                            )
                            break
                        time.sleep(0.05)
                        continue

                    fail_start_time = None
                    info._put_frame(frame)
                    frame_count += 1

                    # 计算实际 FPS（每 60 帧更新一次）
                    if frame_count % 60 == 0:
                        elapsed = time.monotonic() - t_start
                        info.actual_fps = frame_count / max(elapsed, 0.001)

                    # 限速
                    elapsed = time.monotonic() - t0
                    sleep_t = interval - elapsed
                    if sleep_t > 0:
                        time.sleep(sleep_t)

            finally:
                cap.release()

            # 若不是主动停止，则触发外层重连
            if not info._stop_evt.is_set():
                attempt += 1
                info.reconnect_count += 1
            else:
                break

        info.is_running      = False
        info.is_reconnecting = False
        logger.info(f"[RTSPMgr] 捕获线程退出: {info.channel_id}")


    def _open_capture(self, src, gpu_decode: bool) -> Optional[cv2.VideoCapture]:
        """创建 VideoCapture，可选 CUDA 后端。"""
        try:
            params: list[int] = []
            buffer_size = self._capture_buffer_size()
            if str(src).lower().startswith("rtsp://"):
                open_timeout = int(self._get_config_value("inference.rtsp_open_timeout_ms", 5000))
                read_timeout = int(self._get_config_value("inference.rtsp_read_timeout_ms", 5000))
                if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                    params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, open_timeout])
                if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                    params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, read_timeout])
                options = str(self._get_config_value("inference.rtsp_capture_options", "rtsp_transport;tcp") or "")
                previous_options = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
                if options:
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = options
                try:
                    cap = (
                        cv2.VideoCapture(src, cv2.CAP_FFMPEG, params)
                        if params
                        else cv2.VideoCapture(src, cv2.CAP_FFMPEG)
                    )
                finally:
                    if previous_options is None:
                        os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
                    else:
                        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = previous_options
                cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)
                return cap
            if gpu_decode:
                cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
                cap.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY)
            else:
                cap = cv2.VideoCapture(src)
            # RTSP 缓冲优化
            cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)
            return cap
        except Exception as exc:
            logger.error(f"[RTSPMgr] 创建 VideoCapture 失败: {exc}")
            return None

    def _capture_buffer_size(self) -> int:
        value = self._get_config_value("inference.rtsp_buffer_size", _DEFAULT_CAPTURE_BUFFER_SIZE)
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return _DEFAULT_CAPTURE_BUFFER_SIZE
        return max(parsed, 1)

    def _get_config_value(self, key: str, default):
        if self._cfg is None:
            return default
        try:
            return self._cfg.get(key, default)
        except Exception:
            return default

    def _get(self, channel_id: str) -> Optional[StreamInfo]:
        with self._global_lock:
            return self._streams.get(channel_id)


__all__ = ["RTSPStreamManager", "StreamInfo"]
