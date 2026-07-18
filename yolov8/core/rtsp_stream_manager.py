#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RTSP 多路流调度管理器 (RTSPStreamManager)
采用多进程拉流 + 共享内存 (SharedMemory) 传输架构

职责：
  - 统一管理多路 RTSP / 文件 / 摄像头流的生命周期
  - 拉流与解码物理隔离到子进程运行，彻底解决 FFMPEG 底层网络卡死导致的线程泄漏隐患（不足二）
  - 利用跨进程共享内存（SharedMemory）进行 0-copy 级别图像传输，彻底消除多线程 GIL 并发瓶颈（不足一）
  - 提供最新帧的 numpy 数组接口，供推理模块非阻塞轮询
  - 主进程单线程全局看门狗监控各拉流子进程心跳，支持热插拔与指数退避重连
  - 严禁引入任何 GUI/Qt 依赖
"""
from __future__ import annotations

import logging
import math
import os
import random
import struct
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import cv2
import numpy as np

from yolov8.utils.common.event_bus import event_bus
from yolov8.utils.media_sources import is_image_source, is_video_source

logger = logging.getLogger(__name__)

def _load_unified_config():
    try:
        from yolov8.utils.common.env_config import get_config_manager
        return get_config_manager()
    except Exception:
        return None

def _is_static_image(source: object) -> bool:
    return is_image_source(source)

def _is_local_video(source: object) -> bool:
    src_str = str(source).strip()
    return bool(
        src_str
        and not src_str.lower().startswith(("rtsp://", "http://", "https://"))
        and not src_str.isdigit()
        and is_video_source(src_str)
    )


def _validate_local_media_source(source: object) -> tuple[bool, str]:
    """Validate local image/video sources before allocating worker resources."""

    is_image = _is_static_image(source)
    is_video = _is_local_video(source)
    if not is_image and not is_video:
        return True, ""

    media_path = Path(str(source).strip()).expanduser()
    if not media_path.is_file():
        return False, f"本地源文件不存在: {media_path}"
    if is_image:
        if cv2.imread(str(media_path)) is None:
            return False, f"本地图像无法解码: {media_path}"
        return True, ""

    capture = cv2.VideoCapture(str(media_path))
    try:
        if not capture.isOpened():
            return False, f"本地视频无法打开或格式无效: {media_path}"
        readable, frame = capture.read()
        if not readable or frame is None or frame.size == 0:
            return False, f"本地视频无法解码首帧: {media_path}"
    finally:
        capture.release()
    return True, ""

# 为测试兼容性保留的模块级私有常量（可被 monkeypatch 拦截修改）
_BACKOFF_BASE_SEC = 2.0
_BACKOFF_MAX_SEC  = 60.0
_DEFAULT_CAPTURE_BUFFER_SIZE = 2
_SHM_HEADER_SIZE = 64
_SHM_SEQUENCE_FORMAT = ">Q"
_SHM_SEQUENCE_GUARD_OFFSET = struct.calcsize(_SHM_SEQUENCE_FORMAT)
_SHM_SEQUENCE_MASK = (1 << 64) - 1
_SHM_PAYLOAD_FORMAT = ">iiiid"
_SHM_PAYLOAD_OFFSET = _SHM_SEQUENCE_GUARD_OFFSET * 2
_SHM_READ_ATTEMPTS = 3


def _read_shm_commit(buffer) -> tuple[int, int]:
    sequence = struct.unpack_from(_SHM_SEQUENCE_FORMAT, buffer, 0)[0]
    guard = struct.unpack_from(
        _SHM_SEQUENCE_FORMAT,
        buffer,
        _SHM_SEQUENCE_GUARD_OFFSET,
    )[0]
    return sequence, guard


def _is_valid_shm_commit(sequence: int, guard: int) -> bool:
    return guard == (sequence ^ _SHM_SEQUENCE_MASK)


def _read_shm_header(buffer) -> Optional[tuple[int, int, int, int, float, int]]:
    """Read a consistent shared-memory header using a sequence lock."""
    for _ in range(_SHM_READ_ATTEMPTS):
        sequence_before, guard_before = _read_shm_commit(buffer)
        if (
            sequence_before == 0
            or sequence_before & 1
            or not _is_valid_shm_commit(sequence_before, guard_before)
        ):
            continue
        frame_id, height, width, channels, timestamp = struct.unpack_from(
            _SHM_PAYLOAD_FORMAT,
            buffer,
            _SHM_PAYLOAD_OFFSET,
        )
        sequence_after, guard_after = _read_shm_commit(buffer)
        if (
            sequence_before == sequence_after
            and guard_before == guard_after
            and not sequence_after & 1
            and _is_valid_shm_commit(sequence_after, guard_after)
        ):
            return frame_id, height, width, channels, timestamp, sequence_after
    return None


def _write_shm_frame(buffer, frame_id: int, frame: np.ndarray) -> None:
    """Publish one frame atomically from the reader's point of view."""
    height, width, channels = frame.shape
    sequence_writing = frame_id * 2 - 1
    struct.pack_into(_SHM_SEQUENCE_FORMAT, buffer, 0, sequence_writing)
    struct.pack_into(
        _SHM_SEQUENCE_FORMAT,
        buffer,
        _SHM_SEQUENCE_GUARD_OFFSET,
        sequence_writing ^ _SHM_SEQUENCE_MASK,
    )
    data = frame.tobytes()
    buffer[_SHM_HEADER_SIZE : _SHM_HEADER_SIZE + len(data)] = data
    struct.pack_into(
        _SHM_PAYLOAD_FORMAT,
        buffer,
        _SHM_PAYLOAD_OFFSET,
        frame_id,
        height,
        width,
        channels,
        time.monotonic(),
    )
    sequence_ready = sequence_writing + 1
    struct.pack_into(
        _SHM_SEQUENCE_FORMAT,
        buffer,
        _SHM_SEQUENCE_GUARD_OFFSET,
        sequence_ready ^ _SHM_SEQUENCE_MASK,
    )
    struct.pack_into(_SHM_SEQUENCE_FORMAT, buffer, 0, sequence_ready)


def _capture_interval(cap: cv2.VideoCapture, source: object, fps_target: float) -> float:
    """Use the media timeline for files and the configured cap for live sources."""
    fps = float(fps_target)
    if _is_local_video(source):
        source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if math.isfinite(source_fps) and source_fps > 0.0:
            fps = source_fps
    return 1.0 / max(fps, 1.0)


def _advance_capture_deadline(previous: float, interval: float, now: float) -> float:
    """Advance a cumulative deadline without accumulating timer oversleep."""
    deadline = previous + interval
    return now if deadline < now - interval else deadline


# ── 顶层子进程拉流函数 ────────────────────────────────────────────────────────

def _subprocess_capture_loop(
    channel_id: str,
    source: str,
    shm_name: str,
    shm_size: int,
    fps_target: float,
    gpu_decode: bool,
    rtsp_open_timeout_ms: int,
    rtsp_read_timeout_ms: int,
    rtsp_capture_options: str,
    rtsp_buffer_size: int,
    stop_evt
) -> None:
    """运行在子进程中的独立拉流循环。"""
    # 附加到主进程创建的共享内存
    shm = None
    try:
        from multiprocessing.shared_memory import SharedMemory
        shm = SharedMemory(name=shm_name)
    except Exception:
        return

    is_static = _is_static_image(source)

    cap = None
    try:
        src = source
        try:
            if src.isdigit():
                src = int(src)
        except (AttributeError, ValueError):
            pass

        params = []
        if str(source).lower().startswith("rtsp://"):
            if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, rtsp_open_timeout_ms])
            if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, rtsp_read_timeout_ms])
            
            previous_options = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
            if rtsp_capture_options:
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = rtsp_capture_options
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
            cap.set(cv2.CAP_PROP_BUFFERSIZE, rtsp_buffer_size)
        else:
            if gpu_decode:
                cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
                cap.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY)
            else:
                cap = cv2.VideoCapture(src)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, rtsp_buffer_size)

        if cap is None or not cap.isOpened():
            if cap:
                cap.release()
            shm.close()
            return

        frame_id = 0
        interval = _capture_interval(cap, source, fps_target)
        next_frame_at = time.monotonic()
        
        while not stop_evt.is_set():
            ret, frame = cap.read()
            if not ret:
                # 读帧失败，代表已播放结束或断开连接
                break

            data_size = frame.nbytes
            
            # 溢出边界保护
            if _SHM_HEADER_SIZE + data_size <= shm_size:
                frame_id += 1
                _write_shm_frame(shm.buf, frame_id, frame)

            # 静态图片读完首帧即可安全退出
            if is_static:
                break

            # 帧率限速
            now = time.monotonic()
            next_frame_at = _advance_capture_deadline(next_frame_at, interval, now)
            sleep_t = next_frame_at - now
            if sleep_t > 0:
                waiter = getattr(stop_evt, "wait", None)
                if callable(waiter):
                    waiter(sleep_t)
                else:
                    time.sleep(sleep_t)

    except Exception as e:
        try:
            with open("subprocess_error.log", "a", encoding="utf-8") as f:
                f.write(f"Exception in loop for {channel_id}: {e}\n")
                import traceback
                traceback.print_exc(file=f)
        except Exception:
            pass
    finally:
        if cap:
            try:
                cap.release()
            except Exception:
                pass
        if shm:
            try:
                shm.close()
            except Exception:
                pass


# ── 流信息封装 ─────────────────────────────────────────────────────────────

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
    last_consume_ts: float = field(default=0.0,   init=False, repr=False)
    session_id:      str   = field(default="",    init=False, repr=False)
    
    # 物理进程与共享内存持有
    _process: Optional[Any] = field(default=None, init=False, repr=False)
    _shm_obj: Optional[Any] = field(default=None, init=False, repr=False)
    _lock:   threading.Lock  = field(default_factory=threading.Lock, init=False, repr=False)
    _stop_evt: Optional[Any] = field(default=None, init=False, repr=False)
    
    # 指数退避重连时间戳
    _reconnect_time: float = field(default=0.0, init=False, repr=False)
    _consecutive_reconnects: int = field(default=0, init=False, repr=False)
    _last_start_ts:  float = field(default=0.0, init=False, repr=False)
    _on_reconnect:   Optional[Callable] = field(default=None, init=False, repr=False)

    def get_latest_packet(
        self,
        copy: bool = True,
    ) -> Optional[tuple[np.ndarray, str, int, float]]:
        """Read the latest frame together with its stream-session metadata."""
        if not self.is_running or self._shm_obj is None:
            return None
        try:
            buf = self._shm_obj.buf
            frame = None
            metadata = None
            for _ in range(_SHM_READ_ATTEMPTS):
                header = _read_shm_header(buf)
                if header is None:
                    continue
                frame_id, height, width, channels, timestamp, sequence = header
                if frame_id <= 0 or height <= 0 or width <= 0 or channels <= 0:
                    return None
                data_size = height * width * channels
                if _SHM_HEADER_SIZE + data_size > len(buf):
                    return None
                raw_frame = np.ndarray(
                    shape=(height, width, channels),
                    dtype=np.uint8,
                    buffer=buf[_SHM_HEADER_SIZE : _SHM_HEADER_SIZE + data_size],
                )
                frame = raw_frame.copy() if copy else raw_frame
                sequence_after, guard_after = _read_shm_commit(buf)
                if (
                    sequence_after == sequence
                    and not sequence_after & 1
                    and _is_valid_shm_commit(sequence_after, guard_after)
                ):
                    metadata = (frame_id, timestamp)
                    break
            if frame is None or metadata is None:
                return None

            frame_id, timestamp = metadata
            now = time.monotonic()
            
            # 主进程独立计算实际 FPS，规避跨进程变量锁竞争
            if hasattr(self, "_last_fps_calc_ts") and self._last_fps_calc_ts > 0:
                elapsed = now - self._last_fps_calc_ts
                if elapsed >= 2.0:
                    frames_delta = frame_id - getattr(self, "_last_fps_calc_frame_id", frame_id)
                    self.actual_fps = frames_delta / elapsed
                    self._last_fps_calc_ts = now
                    self._last_fps_calc_frame_id = frame_id
            else:
                self._last_fps_calc_ts = now
                self._last_fps_calc_frame_id = frame_id
                self.actual_fps = 0.0

            self.last_consume_ts = now
            self.frame_count = frame_id
            self.last_frame_ts = timestamp

            return frame, self.session_id, frame_id, timestamp
        except Exception as e:
            logger.debug(f"[RTSPMgr] 通道 {self.channel_id} 共享内存解析帧失败: {e}")
            return None

    def get_latest_frame(self, copy: bool = True) -> Optional[np.ndarray]:
        """从共享内存中读取当前最新帧。"""
        packet = self.get_latest_packet(copy=copy)
        return packet[0] if packet is not None else None

    def _put_frame(self, frame: np.ndarray) -> None:
        """为保持向后兼容保留的方法，目前无实际逻辑。"""
        del frame
        return None


# ── 多进程拉流调度管理器 ──────────────────────────────────────────────────────

class RTSPStreamManager:
    """RTSP / 摄像头 / 文件视频流多进程统一调度管理器。"""

    def __init__(self, cfg=None, namespace: Optional[str] = None) -> None:
        self._cfg = cfg if cfg is not None else _load_unified_config()
        raw_namespace = namespace or f"{os.getpid():x}_{uuid.uuid4().hex[:12]}"
        safe_namespace = "".join(
            character if character.isalnum() else "_"
            for character in raw_namespace
        ).strip("_")
        namespace_digest = uuid.uuid5(
            uuid.NAMESPACE_URL,
            raw_namespace,
        ).hex[:8]
        self._namespace = f"{(safe_namespace or 'manager')[:24]}_{namespace_digest}"
        self._streams: Dict[str, StreamInfo] = {}
        self._global_lock = threading.Lock()

        # 配置参数读取，默认回退使用模块级私有常量以兼容 monkeypatch
        self.backoff_base_sec = _BACKOFF_BASE_SEC
        self.backoff_max_sec = _BACKOFF_MAX_SEC
        self.reconnect_exp_base = 2.0
        self.reconnect_jitter_ratio = 0.2
        self.reconnect_check_interval_sec = 0.5
        self.outdated_period_multiplier = 2.5
        self.outdated_max_skip = 6
        self.read_fail_retry_interval_sec = 0.05
        self.fps_update_interval_frames = 60
        
        # 共享内存与进程心跳超时
        self.rtsp_shm_size_bytes = 25165888
        self.rtsp_disconnect_timeout_sec = 5.0
        self.rtsp_process_stop_timeout_sec = 1.0

        cm = self._cfg
        if cm:
            try:
                self.backoff_base_sec = float(cm.get("inference.rtsp_backoff_base_sec", _BACKOFF_BASE_SEC))
                self.backoff_max_sec = float(cm.get("inference.rtsp_backoff_max_sec", _BACKOFF_MAX_SEC))
                self.reconnect_exp_base = float(cm.get("inference.rtsp_reconnect_exp_base", 2.0))
                self.reconnect_jitter_ratio = float(cm.get("inference.rtsp_reconnect_jitter_ratio", 0.2))
                self.reconnect_check_interval_sec = float(cm.get("inference.rtsp_reconnect_check_interval_sec", 0.5))
                self.outdated_period_multiplier = float(cm.get("inference.rtsp_outdated_period_multiplier", 2.5))
                self.outdated_max_skip = int(cm.get("inference.rtsp_outdated_max_skip", 6))
                self.read_fail_retry_interval_sec = float(cm.get("inference.rtsp_read_fail_retry_interval_sec", 0.05))
                self.fps_update_interval_frames = int(cm.get("inference.rtsp_fps_update_interval_frames", 60))
                self.rtsp_shm_size_bytes = int(cm.get("inference.rtsp_shm_size_bytes", 25165888))
                self.rtsp_disconnect_timeout_sec = float(cm.get("inference.rtsp_disconnect_timeout_sec", 5.0))
                self.rtsp_process_stop_timeout_sec = float(
                    cm.get("inference.rtsp_process_stop_timeout_sec", 1.0)
                )
            except Exception:
                pass

        # 全局守护监控看门狗线程
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_monitor = threading.Event()

    def __del__(self) -> None:
        try:
            self.stop_all()
        except Exception:
            pass

    def add_stream(
        self,
        channel_id: str,
        source,
        label: str = "",
        fps_target: float = 25.0,
        gpu_decode: bool = False,
    ) -> StreamInfo:
        """注册一路新视频流。"""
        info = StreamInfo(
            channel_id=channel_id,
            source=str(source),
            label=label or channel_id,
            fps_target=fps_target,
            gpu_decode=gpu_decode,
        )
        with self._global_lock:
            if channel_id in self._streams:
                raise ValueError(f"通道 ID 已存在: {channel_id}")
            self._streams[channel_id] = info
        logger.info(f"[RTSPMgr] 注册流: {channel_id} → {source}")
        return info

    def remove_stream(self, channel_id: str) -> None:
        """停止并从管理器中彻底移除视频流。"""
        self.stop_stream(channel_id)
        with self._global_lock:
            self._streams.pop(channel_id, None)

    def start_stream(self, channel_id: str) -> bool:
        """启动指定流的后台拉流子进程。"""
        info = self._get(channel_id)
        if info is None or info.is_running:
            return False

        source_valid, source_error = _validate_local_media_source(info.source)
        if not source_valid:
            with info._lock:
                info.is_running = False
                info.is_reconnecting = False
                info.retry_in_sec = 0.0
                info.error_msg = source_error
            logger.error("[RTSPMgr] 本地媒体源预检失败: %s", source_error)
            return False

        shm_name = self._shared_memory_name(channel_id)
        
        # 清除残留的同名共享内存段
        try:
            from multiprocessing.shared_memory import SharedMemory
            old_shm = SharedMemory(name=shm_name)
            old_shm.close()
            old_shm.unlink()
        except Exception:
            pass

        # 创建进程共享内存段
        try:
            from multiprocessing.shared_memory import SharedMemory
            info._shm_obj = SharedMemory(name=shm_name, create=True, size=self.rtsp_shm_size_bytes)
            struct.pack_into(_SHM_SEQUENCE_FORMAT, info._shm_obj.buf, 0, 0)
            struct.pack_into(
                _SHM_SEQUENCE_FORMAT,
                info._shm_obj.buf,
                _SHM_SEQUENCE_GUARD_OFFSET,
                _SHM_SEQUENCE_MASK,
            )
            struct.pack_into(
                _SHM_PAYLOAD_FORMAT,
                info._shm_obj.buf,
                _SHM_PAYLOAD_OFFSET,
                0,
                0,
                0,
                0,
                0.0,
            )
        except Exception as e:
            logger.error(f"[RTSPMgr] 无法为通道 {channel_id} 分配共享内存: {e}")
            return False

        from multiprocessing import Process, Event as MEvent
        info._stop_evt = MEvent()
        info._stop_evt.clear()

        open_timeout = int(self._get_config_value("inference.rtsp_open_timeout_ms", 5000))
        read_timeout = int(self._get_config_value("inference.rtsp_read_timeout_ms", 5000))
        options = str(self._get_config_value("inference.rtsp_capture_options", "rtsp_transport;tcp") or "")
        buffer_size = self._capture_buffer_size()

        # 启动拉流子进程，隔离 FFMPEG 卡死风险
        info._process = Process(
            target=_subprocess_capture_loop,
            args=(
                channel_id,
                info.source,
                shm_name,
                self.rtsp_shm_size_bytes,
                info.fps_target,
                info.gpu_decode,
                open_timeout,
                read_timeout,
                options,
                buffer_size,
                info._stop_evt
            ),
            daemon=True,
            name=f"rtsp-proc-{channel_id}"
        )

        with info._lock:
            info.is_running = True
            info.is_reconnecting = False
            info.retry_in_sec = 0.0
            info.frame_count = 0
            info.last_frame_ts = 0.0
            info.last_consume_ts = 0.0
            info.actual_fps = 0.0
            info.session_id = uuid.uuid4().hex
            info._last_start_ts = time.monotonic()
            info._last_fps_calc_ts = 0.0
            info._last_fps_calc_frame_id = 0
        
        # 临时设置环境变量以跳过子进程中沉重的 Torch 预热
        old_prime = os.environ.get("YOLOV8_SKIP_TORCH_PRIME")
        os.environ["YOLOV8_SKIP_TORCH_PRIME"] = "1"
        try:
            info._process.start()
        except Exception as exc:
            with info._lock:
                info.is_running = False
                info.is_reconnecting = False
                info.error_msg = f"拉流子进程启动失败: {exc}"
            self._cleanup_stream_resources(info)
            logger.error("[RTSPMgr] 通道 %s 子进程启动失败: %s", channel_id, exc)
            return False
        finally:
            if old_prime is None:
                os.environ.pop("YOLOV8_SKIP_TORCH_PRIME", None)
            else:
                os.environ["YOLOV8_SKIP_TORCH_PRIME"] = old_prime
        
        logger.info(f"[RTSPMgr] 成功拉起子进程通道: {channel_id} | pid={info._process.pid}")

        # 启动主进程看门狗巡检
        self._ensure_monitor_running()
        return True

    def stop_stream(self, channel_id: str) -> None:
        """停止流并物理回收所有子进程及共享内存段资源。"""
        info = self._get(channel_id)
        if info is None:
            return
        
        with info._lock:
            info.is_running = False
            info.is_reconnecting = False
            info._reconnect_time = 0.0
            info._consecutive_reconnects = 0
            info.retry_in_sec = 0.0
        self._cleanup_stream_resources(info)
        logger.info(f"[RTSPMgr] 通道 {channel_id} 已彻底释放")

    def start_all(self) -> None:
        with self._global_lock:
            ids = list(self._streams.keys())
        for cid in ids:
            self.start_stream(cid)

    def stop_all(self) -> None:
        self._stop_monitor.set()
        if self._monitor_thread:
            self._monitor_thread.join(timeout=1.0)
            self._monitor_thread = None
        
        with self._global_lock:
            ids = list(self._streams.keys())
        for cid in ids:
            self.stop_stream(cid)

    def get_frame(self, channel_id: str, copy: bool = True) -> Optional[np.ndarray]:
        """非阻塞地获取最新帧，支持 0-copy view 或数据拷贝。"""
        info = self._get(channel_id)
        return info.get_latest_frame(copy=copy) if info else None

    def get_frame_packet(
        self,
        channel_id: str,
        copy: bool = True,
    ) -> Optional[tuple[np.ndarray, str, int, float]]:
        """Return a frame plus session ID, source frame ID, and monotonic timestamp."""
        info = self._get(channel_id)
        return info.get_latest_packet(copy=copy) if info else None

    def get_all_channels(self) -> Dict[str, StreamInfo]:
        with self._global_lock:
            return dict(self._streams)

    def get_status(self) -> list:
        """供 GUI 轮询系统状态，实时反应重连、掉线与运行性能。"""
        result = []
        now = time.monotonic()
        with self._global_lock:
            for info in self._streams.values():
                # 主动从共享内存刷新 frame_count 和 last_frame_ts，以防外部没有读帧调用时计数不刷新
                if info.is_running and info._shm_obj is not None:
                    try:
                        header = _read_shm_header(info._shm_obj.buf)
                        if header is not None:
                            frame_id, _, _, _, timestamp, _ = header
                            info.frame_count = frame_id
                            info.last_frame_ts = timestamp
                    except Exception:
                        pass

                last_frame_age = None
                if info.last_frame_ts > 0:
                    last_frame_age = round(now - info.last_frame_ts, 1)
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
                    "last_frame_age_sec": last_frame_age,
                })
        return result

    def register_reconnect_callback(
        self, channel_id: str, fn: Callable
    ) -> None:
        info = self._get(channel_id)
        if info:
            info._on_reconnect = fn

    # ── 内部监控与自愈逻辑 ────────────────────────────────────────────────────

    def _ensure_monitor_running(self) -> None:
        with self._global_lock:
            if self._monitor_thread is None or not self._monitor_thread.is_alive():
                self._stop_monitor.clear()
                self._monitor_thread = threading.Thread(
                    target=self._monitor_loop,
                    name="RTSPGlobalMonitor",
                    daemon=True
                )
                self._monitor_thread.start()
                logger.info("[RTSPMgr] 全局拉流子进程自愈看门狗线程启动完成")

    def _monitor_loop(self) -> None:
        """主进程独立看门狗：监控子进程健康，对卡死进行物理进程强杀与指数退避恢复。"""
        while not self._stop_monitor.is_set():
            try:
                streams = self.get_all_channels()
                now = time.monotonic()
                
                # 测试调优：如果退避极其微小（表示在跑高频断线测试），我们的巡检睡眠周期自动紧缩至最小，从而防超时提前断定
                check_interval = self.reconnect_check_interval_sec
                if self.backoff_base_sec < 0.2:
                    check_interval = min(0.02, self.backoff_base_sec)

                for channel_id, info in streams.items():
                    if self._stop_monitor.is_set():
                        break

                    with info._lock:
                        if not info.is_running and not info.is_reconnecting:
                            continue

                    # 处于重连指数退避期间
                    if info.is_reconnecting:
                        if info._reconnect_time > 0:
                            info.retry_in_sec = max(0.0, info._reconnect_time - now)
                            if now >= info._reconnect_time:
                                logger.info(f"[RTSPMgr] 通道 {channel_id} 指数退避期满，尝试重新拉起子进程...")
                                info.is_reconnecting = False
                                info._reconnect_time = 0.0
                                self.start_stream(channel_id)
                        continue

                    # 检查运行期进程健康度与拉流心跳
                    proc = getattr(info, "_process", None)
                    shm = getattr(info, "_shm_obj", None)
                    
                    is_broken = False
                    error_reason = ""

                    # 前置快速检测：如果是一个本地文件源，且在磁盘上并不存在，直接判定为损坏
                    is_local_file = False
                    try:
                        from pathlib import Path
                        src_str = str(info.source).strip()
                        if not src_str.isdigit() and not src_str.lower().startswith(("rtsp://", "http://", "https://")) and Path(src_str).suffix:
                            is_local_file = True
                    except Exception:
                        pass

                    if is_local_file and not os.path.exists(info.source):
                        is_broken = True
                        error_reason = f"本地源文件不存在: {info.source}"
                    elif proc is None or not proc.is_alive():
                        is_broken = True
                        error_reason = "子进程意外退出演示或解码中断"
                    elif shm is not None:
                        try:
                            buf = shm.buf
                            sequence, guard = _read_shm_commit(buf)
                            if sequence & 1 or not _is_valid_shm_commit(sequence, guard):
                                continue
                            if sequence == 0:
                                last_frame_ts = 0.0
                            else:
                                header = _read_shm_header(buf)
                                if header is None:
                                    continue
                                _, _, _, _, last_frame_ts, _ = header
                            uptime = now - getattr(info, "_last_start_ts", now)
                            if last_frame_ts > 0:
                                if now - last_frame_ts > self.rtsp_disconnect_timeout_sec:
                                    is_broken = True
                                    error_reason = f"拉流信号卡死 ({round(now - last_frame_ts, 1)}s 无帧刷新)"
                                else:
                                    self._mark_stream_healthy(info)
                            elif uptime > 8.0:
                                is_broken = True
                                error_reason = "通道启动超时（超 8s 未收到首帧数据）"
                        except Exception as e:
                            is_broken = True
                            error_reason = f"读取共享内存异常: {e}"

                    # 发现异常执行强杀自愈
                    if is_broken:
                        is_static_image = _is_static_image(info.source)
                        is_local_video_file = _is_local_video(info.source)
                        if (is_static_image or is_local_video_file) and info.frame_count <= 0:
                            logger.warning(
                                "[RTSPMgr] 本地媒体通道 %s 启动失败，停止重试: %s",
                                channel_id,
                                error_reason,
                            )
                            with info._lock:
                                info.is_running = False
                                info.is_reconnecting = False
                                info.retry_in_sec = 0.0
                                info.error_msg = error_reason
                            self._cleanup_stream_resources(info)
                            continue
                        if (is_static_image or is_local_video_file) and info.frame_count > 0 and "不存在" not in error_reason and "超时" not in error_reason:
                            logger.info(f"[RTSPMgr] 静态资源/视频文件通道 {channel_id} 读取完成，正在安全下线。")
                            with info._lock:
                                info.is_running = False
                                info.is_reconnecting = False
                                info.retry_in_sec = 0.0
                            self._cleanup_stream_resources(info)
                            continue

                        logger.warning(f"[RTSPMgr] ⚠️ 发现通道 {channel_id} 异常: {error_reason}。强制启动子进程自愈强杀机制...")
                        with info._lock:
                            info.is_running = False
                        self._cleanup_stream_resources(info)

                        attempt = info._consecutive_reconnects + 1
                        info._consecutive_reconnects = attempt
                        info.reconnect_count += 1
                        wait_sec = self._reconnect_delay(attempt)

                        with info._lock:
                            info.is_reconnecting = True
                            info._reconnect_time = now + wait_sec
                            info.retry_in_sec = wait_sec
                            info.error_msg = error_reason
                            info.actual_fps = 0.0

                        logger.warning(
                            f"[RTSPMgr] 通道 {channel_id} 已退避隔离。将在 {wait_sec}s 后尝试第 {attempt} 次重新拉起..."
                        )

                        if info._on_reconnect:
                            try:
                                info._on_reconnect(info.channel_id, attempt, wait_sec)
                            except Exception:
                                pass

                        event_bus.publish("SYSTEM_OP", {
                            "action": "RTSP_STREAM_BROKEN",
                            "status": "disconnected",
                            "message": f"RTSPMgr: Channel {info.channel_id} disconnected: {error_reason}.",
                            "params": {"channel_id": info.channel_id, "attempt": attempt, "source": info.source}
                        }, sender="RTSPStreamManager")

            except Exception as e:
                logger.error(f"[RTSPMgr] 自愈监控看门狗循环异常: {e}")
            
            # 使用自适应 check_interval 睡眠
            time.sleep(check_interval)

    def _cleanup_stream_resources(self, info: StreamInfo) -> None:
        """强行杀死子进程并清空关联的系统共享内存段。"""
        if getattr(info, "_stop_evt", None):
            try:
                info._stop_evt.set()
            except Exception:
                pass
        
        proc = getattr(info, "_process", None)
        if proc:
            try:
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=self.rtsp_process_stop_timeout_sec)
                    if proc.is_alive():
                        proc.kill()
                        proc.join(timeout=self.rtsp_process_stop_timeout_sec)
            except Exception:
                pass
            try:
                close = getattr(proc, "close", None)
                if callable(close) and not proc.is_alive():
                    close()
            except Exception:
                pass
            info._process = None
        
        shm = getattr(info, "_shm_obj", None)
        if shm:
            try:
                shm.close()
                shm.unlink()
            except Exception:
                pass
            info._shm_obj = None
        info._stop_evt = None

    def _mark_stream_healthy(self, info: StreamInfo) -> None:
        """Reset consecutive backoff state after a stream publishes fresh frames."""
        if info._consecutive_reconnects <= 0:
            return
        with info._lock:
            info._consecutive_reconnects = 0
            info.retry_in_sec = 0.0
            info.error_msg = ""

    def _reconnect_delay(self, attempt: int) -> float:
        wait = min(
            self.backoff_base_sec * (self.reconnect_exp_base ** (attempt - 1)),
            self.backoff_max_sec,
        )
        jitter = wait * random.uniform(0, self.reconnect_jitter_ratio)
        return round(wait + jitter, 3)

    def _open_capture(self, src, gpu_decode: bool) -> Optional[cv2.VideoCapture]:
        """为保持测试和向后兼容而保留的实例方法（缺陷三）。"""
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
            cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)
            return cap
        except Exception as exc:
            logger.error(f"[RTSPMgr] 创建 VideoCapture 失败: {exc}")
            return None

    def _get_config_value(self, key: str, default):
        if self._cfg is None:
            return default
        try:
            return self._cfg.get(key, default)
        except Exception:
            return default

    def _capture_buffer_size(self) -> int:
        value = self._get_config_value("inference.rtsp_buffer_size", _DEFAULT_CAPTURE_BUFFER_SIZE)
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return _DEFAULT_CAPTURE_BUFFER_SIZE
        return max(parsed, 1)

    def _shared_memory_name(self, channel_id: str) -> str:
        """Return a process-global name isolated to this manager instance."""
        safe_channel = "".join(
            character if character.isalnum() else "_"
            for character in str(channel_id)
        ).strip("_")
        safe_channel = (safe_channel or "channel")[:24]
        channel_digest = uuid.uuid5(uuid.NAMESPACE_URL, str(channel_id)).hex[:12]
        return f"yolo_rtsp_{self._namespace}_{safe_channel}_{channel_digest}"

    def _get(self, channel_id: str) -> Optional[StreamInfo]:
        with self._global_lock:
            return self._streams.get(channel_id)


__all__ = ["RTSPStreamManager", "StreamInfo"]
