#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视频推理线程 (VideoThread)

职责：在后台 QThread 中持续执行 YOLO 推理，并通过信号槽向 UI 层
      发送推理结果帧和统计信息，确保 UI 主线程完全不阻塞。

约束：
  - 禁止在此线程中直接操作任何 QWidget 控件。
  - 所有配置参数均通过 GUIConfigManager 从 config.yaml 读取，绝对禁止硬编码。
  - 推理结果以标准 Python 字典或 QPixmap 形式通过信号传出。
"""
from __future__ import annotations

import logging
import time
import threading
from typing import Any, Callable, Optional

import cv2
import numpy as np

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from yolov8.config.config_utils import GUIConfigManager
from yolov8.core.inference.backend_runtime_status import (
    build_backend_runtime_status,
)
from yolov8.core.inference.inference_engine import InferenceEngine as UnifiedInferenceEngine
from yolov8.utils.inference_config import build_inference_params, get_inference_model_path
from yolov8.utils.media_sources import is_image_source
from yolov8.core.alert_rule_engine import AlertRuleEngine
from yolov8.core.nvr_clipper import NVRClipper
from yolov8.core.vlm_rule_engine import VLMRuleEngine
from yolov8.core.twin_websocket_streamer import TwinWebSocketStreamer

logger = logging.getLogger(__name__)


class VideoThread(QThread):
    """
    YOLO 视频推理后台线程。

    Signals:
        frame_ready (QPixmap):   每帧推理结果画面（带标注框）。
        stats_updated (dict):    每帧的统计信息字典，包含 fps/count/classes。
        error_occurred (str):    出现异常时发出的错误描述字符串。
        status_changed (str):    线程状态文本变化（"Running" / "Stopped" 等）。
    """

    frame_ready    = Signal(object)
    stats_updated  = Signal(dict)
    error_occurred = Signal(str)
    status_changed = Signal(str)
    detections_ready = Signal(np.ndarray, list)
    model_reload_succeeded = Signal(str)
    model_reload_failed = Signal(str, str, str)
    backend_policy_reload_succeeded = Signal(dict)
    backend_policy_reload_failed = Signal(str)
    backend_status_changed = Signal(dict)

    def __init__(
        self,
        parent=None,
        *,
        engine_factory: Callable[[Any], Any] | None = None,
    ) -> None:
        super().__init__(parent)
        self._config         = GUIConfigManager()
        self._engine_factory = engine_factory
        self._running        = False
        self._show_frames    = True   # False 时跳过 result.plot()，节省 CPU/GPU
        self._runtime_integrations_enabled = True
        self._source: Optional[int | str] = None
        self._engine         = None
        self._model          = None
        self._active_model_path: str = ""
        self._backend_status: dict = {}
        self._pending_model_path: str = ""
        self._pending_backend_policy_reload = False
        self._model_reload_lock = threading.Lock()
        self._device         = "auto"
        self._cap: Optional[cv2.VideoCapture] = None
        self._rtsp_manager = None
        self._filter_classes: Optional[list[int]] = None
        # 动态推理参数（可通过 update_config() 实时修改）
        self._dyn_conf: Optional[float] = None
        self._dyn_iou:  Optional[float] = None
        self._reconnect_delay = 1.0
        self._alert_engine = None

    # ------------------------------------------------------------------
    # 公有控制 API
    # ------------------------------------------------------------------

    def set_source(self, source: int | str) -> None:
        """设置推理源（摄像头 ID 整数，或视频/图片文件路径字符串）。"""
        self._source = source

    @property
    def source(self) -> str:
        return str(self._source) if self._source is not None else "0"

    @property
    def conf(self) -> float:
        return self._dyn_conf if self._dyn_conf is not None else float(build_inference_params(self._config)["conf"])

    @property
    def iou(self) -> float:
        return self._dyn_iou if self._dyn_iou is not None else float(build_inference_params(self._config)["iou"])

    @property
    def active_model_path(self) -> str:
        return self._active_model_path

    @property
    def backend_status(self) -> dict:
        return dict(self._backend_status)

    @property
    def pending_model_path(self) -> str:
        with self._model_reload_lock:
            return self._pending_model_path

    @property
    def backend_policy_reload_pending(self) -> bool:
        with self._model_reload_lock:
            return self._pending_backend_policy_reload

    def request_model_reload(self, model_path: str) -> None:
        normalized = str(model_path or "").strip()
        if not normalized:
            return
        with self._model_reload_lock:
            self._pending_model_path = normalized

    def request_backend_policy_reload(self) -> None:
        """Request a policy-managed backend selection at the next frame boundary."""

        with self._model_reload_lock:
            self._pending_backend_policy_reload = True

    def set_show_frames(self, visible: bool) -> None:
        """控制是否渲染并发射帧画面（False 时跳过 plot()，节省 CPU/GPU）。"""
        self._show_frames = visible

    def set_runtime_integrations_enabled(self, enabled: bool) -> None:
        """Enable or disable alert, VLM, twin and MLOps frame side effects."""

        self._runtime_integrations_enabled = bool(enabled)

    def set_filter_classes(self, class_ids: Optional[list[int]]) -> None:
        """
        动态更新类别过滤列表（线程安全，下一帧推理时生效）。

        Args:
            class_ids: 需要检测的 YOLO 类别 ID 列表；传 None 则不过滤（显示全部）。
        """
        self._filter_classes = class_ids if class_ids else None

    def update_config(self, conf: float, iou: float) -> None:
        """
        动态更新推理置信度和 IOU 阈值（线程安全，下一帧生效）。
        供 MainWindow 在设置保存后调用，无需重启线程。

        Args:
            conf: 新的置信度阈值 (0.01 ~ 0.99)
            iou:  新的 IOU 阈值 (0.01 ~ 0.99)
        """
        self._dyn_conf = max(0.01, min(0.99, float(conf)))
        self._dyn_iou  = max(0.01, min(0.99, float(iou)))
        logger.debug("VideoThread: 动态更新 conf=%.2f, iou=%.2f", self._dyn_conf, self._dyn_iou)

    def update_params(self, conf: float, iou: float) -> None:
        """Backward-compatible alias used by older tests and callers."""
        self.update_config(conf, iou)

    def stop(self) -> None:
        """发出停止信号（非阻塞）。
        调用方在 closeEvent 中负责等待线程退出，此处不阻塞主线程。"""
        self._running = False

    def _release_runtime_resources(self) -> None:
        with self._model_reload_lock:
            self._pending_model_path = ""
            self._pending_backend_policy_reload = False
        manager = self._rtsp_manager
        self._rtsp_manager = None
        if manager is not None:
            try:
                manager.stop_all()
            except Exception as exc:
                logger.debug("VideoThread: 拉流资源释放失败: %s", exc, exc_info=True)

        engine = self._engine
        self._engine = None
        self._model = None
        self._active_model_path = ""
        self._backend_status = {}
        if engine is not None:
            try:
                engine.release()
            except Exception as exc:
                logger.debug("VideoThread: 推理引擎释放失败: %s", exc, exc_info=True)
        self._running = False

    def _take_pending_model_path(self) -> str:
        with self._model_reload_lock:
            model_path = self._pending_model_path
            self._pending_model_path = ""
            return model_path

    def _take_pending_backend_policy_reload(self) -> bool:
        with self._model_reload_lock:
            pending = self._pending_backend_policy_reload
            self._pending_backend_policy_reload = False
            return pending

    def _create_policy_engine(self):
        engine_factory = self._engine_factory or UnifiedInferenceEngine
        return engine_factory(self._config)

    @staticmethod
    def _release_engine(engine) -> None:
        if engine is None:
            return
        release = getattr(engine, "release", None)
        if not callable(release):
            return
        try:
            release()
        except Exception as exc:
            logger.debug(
                "VideoThread: failed to release inference engine: %s",
                exc,
                exc_info=True,
            )

    def _load_policy_engine(self):
        """Load a policy-selected backend without touching the active engine."""

        candidate_engine = self._create_policy_engine()
        try:
            candidate_engine.load_model()
        except Exception:
            self._release_engine(candidate_engine)
            raise
        return candidate_engine

    def _restore_previous_model_after_reload_failure(
        self,
        previous_model_path: str,
        previous_backend_status: dict | None = None,
    ) -> str:
        if self._engine is None or not previous_model_path:
            self._model = None
            self._active_model_path = ""
            return ""
        current_model = getattr(self._engine, "model", None)
        current_path = str(
            getattr(self._engine, "active_model_path", "") or ""
        )
        if current_model is not None and current_path == previous_model_path:
            self._model = current_model
            self._active_model_path = previous_model_path
            self._update_backend_status(previous_backend_status)
            return previous_model_path
        try:
            self._engine.load_model(previous_model_path)
            self._model = self._engine.model
            self._active_model_path = previous_model_path
            self._update_backend_status(previous_backend_status)
            logger.info("VideoThread: 模型切换失败后已恢复 -> %s", previous_model_path)
            return previous_model_path
        except Exception as restore_exc:
            logger.error("VideoThread: 模型回退失败 -> %s: %s", previous_model_path, restore_exc, exc_info=True)
            current_model = getattr(self._engine, "model", None)
            if current_model is not None:
                self._model = current_model
                self._active_model_path = previous_model_path
                self._update_backend_status(previous_backend_status)
                return previous_model_path
            self._model = None
            self._active_model_path = ""
            return ""

    def _apply_pending_model_reload(self) -> None:
        model_path = self._take_pending_model_path()
        if not model_path or model_path == self._active_model_path:
            return
        if self._engine is None:
            self.request_model_reload(model_path)
            return
        previous_model_path = self._active_model_path
        previous_backend_status = self.backend_status
        try:
            self._engine.load_model(model_path)
        except Exception as exc:
            restored_path = self._restore_previous_model_after_reload_failure(
                previous_model_path,
                previous_backend_status,
            )
            logger.error("VideoThread: 运行中模型切换失败 -> %s: %s", model_path, exc, exc_info=True)
            self.model_reload_failed.emit(model_path, restored_path, str(exc))
            return
        self._model = self._engine.model
        self._active_model_path = model_path
        self._update_backend_status()
        logger.info("VideoThread: 运行中模型已切换 -> %s", model_path)
        self.model_reload_succeeded.emit(model_path)

    def _apply_pending_backend_policy_reload(self) -> None:
        if not self._take_pending_backend_policy_reload():
            return
        if self._engine is None:
            self.request_backend_policy_reload()
            return

        started_at = time.monotonic()
        try:
            candidate_engine = self._load_policy_engine()
        except Exception as exc:
            logger.error(
                "VideoThread: 运行中后端策略重载失败: %s",
                exc,
                exc_info=True,
            )
            self.backend_policy_reload_failed.emit(str(exc))
            return

        previous_engine = self._engine
        self._engine = candidate_engine
        self._model = candidate_engine.model
        self._active_model_path = str(
            getattr(candidate_engine, "active_model_path", "") or ""
        )
        self._device = str(
            getattr(candidate_engine, "active_backend_device", "") or self._device
        )
        self._update_backend_status()
        if previous_engine is not candidate_engine:
            self._release_engine(previous_engine)
        status = self.backend_status
        status["reload_elapsed_ms"] = round(
            (time.monotonic() - started_at) * 1000.0,
            3,
        )
        logger.info(
            "VideoThread: 后端策略已重载 -> backend=%s, device=%s",
            status.get("backend"),
            status.get("device"),
        )
        self.backend_policy_reload_succeeded.emit(status)

    def _get_alert_engine(self):
        """Load the shared rule engine once before evaluating live detections."""
        if self._alert_engine is None:
            self._alert_engine = AlertRuleEngine.instance()
            self._alert_engine.load_rules()
        return self._alert_engine

    def _run_runtime_integrations(
        self,
        *,
        detections_pixel: list,
        detections_norm: list,
        frame: np.ndarray,
        camera_id: int,
        frame_width: int,
        frame_height: int,
    ) -> None:
        """Run optional frame side effects outside the core inference path."""

        streamer = TwinWebSocketStreamer.instance()
        if streamer._running:
            try:
                streamer.push_frame(
                    detections_pixel,
                    cam_id=camera_id,
                    frame_w=frame_width,
                    frame_h=frame_height,
                )
            except Exception as exc:
                logger.debug("TwinWebSocketStreamer push error: %s", exc)

        try:
            self._get_alert_engine().evaluate(
                detections_norm,
                cam_id=camera_id,
            )
        except Exception as exc:
            logger.debug("AlertRuleEngine evaluate error: %s", exc)

        try:
            vlm_engine = VLMRuleEngine.instance()
            now = time.time()
            should_evaluate = any(
                rule.enabled
                and now - rule._last_trigger >= rule.cooldown_sec
                and vlm_engine._first_gate(rule, detections_norm)
                for rule in vlm_engine.get_rules()
            )
            if should_evaluate:
                vlm_engine.evaluate(
                    detections=detections_norm,
                    cam_id=camera_id,
                    frame_image=frame,
                )
        except Exception as exc:
            logger.debug("VLMRuleEngine evaluate error: %s", exc)

    @staticmethod
    def _buffer_nvr_frame(frame: np.ndarray) -> None:
        """Feed the active evidence buffer without creating an NVR singleton."""
        clipper = NVRClipper.existing_instance()
        if clipper is not None:
            clipper.push_frame(frame)

    @staticmethod
    def _read_stream_packet(manager, channel_id: str):
        """Read source metadata when supported, with legacy-manager fallback."""

        packet_reader = getattr(manager, "get_frame_packet", None)
        if callable(packet_reader):
            packet = packet_reader(channel_id, copy=True)
            if packet is None:
                return None, "", 0, 0.0
            if isinstance(packet, (tuple, list)) and len(packet) == 4:
                frame, session_id, frame_id, timestamp = packet
                return frame, str(session_id or ""), int(frame_id or 0), float(
                    timestamp or 0.0
                )

        frame = manager.get_frame(channel_id, copy=True)
        return frame, "", 0, 0.0

    @staticmethod
    def _build_detection_payloads(result, frame: np.ndarray) -> tuple[list, list]:
        """Build pixel and normalized detection payloads for shared integrations."""
        boxes = getattr(result, "boxes", None)
        names = getattr(result, "names", None) or {}
        detections_pixel = []
        detections_norm = []
        if boxes is None or boxes.xyxy is None:
            return detections_pixel, detections_norm

        height, width = frame.shape[:2]
        for index in range(len(boxes)):
            class_id = int(boxes.cls[index].item())
            label = names.get(class_id, str(class_id))
            confidence = float(boxes.conf[index].item())
            xyxy = boxes.xyxy[index].tolist()
            track_id = (
                int(boxes.id[index].item())
                if boxes.id is not None
                else f"obj_{index}"
            )
            detections_pixel.append(
                {
                    "class_name": label,
                    "conf": confidence,
                    "bbox": xyxy,
                    "track_id": track_id,
                }
            )
            detections_norm.append(
                {
                    "class_name": label,
                    "conf": confidence,
                    "bbox": [
                        xyxy[0] / width,
                        xyxy[1] / height,
                        xyxy[2] / width,
                        xyxy[3] / height,
                    ],
                    "track_id": track_id,
                }
            )
        return detections_pixel, detections_norm

    def load_model(self) -> None:
        """
        按统一推理配置加载 YOLO 模型权重。
        必须在 start() 之前调用，或在子线程内部调用（本实现在 run() 内调用）。
        """
        model_path = get_inference_model_path(self._config, self._config.get_model_path())
        params = build_inference_params(self._config)
        candidate_engine = self._load_policy_engine()
        previous_engine = self._engine
        self._engine = candidate_engine
        self._model = candidate_engine.model
        self._active_model_path = str(
            getattr(candidate_engine, "active_model_path", "") or model_path
        )
        self._device = str(
            getattr(candidate_engine, "active_backend_device", "")
            or params["device"]
        )
        self._update_backend_status()
        if previous_engine is not None and previous_engine is not candidate_engine:
            self._release_engine(previous_engine)
        log_method = (
            logger.warning
            if self._backend_status.get("degraded")
            else logger.info
        )
        log_method(
            "VideoThread: 模型已加载 -> %s (backend=%s, device=%s)",
            self._active_model_path,
            getattr(candidate_engine, "active_backend", "") or "unknown",
            self._device,
        )

    def _update_backend_status(
        self,
        fallback_status: dict | None = None,
    ) -> None:
        status = (
            dict(fallback_status)
            if fallback_status
            else build_backend_runtime_status(self._engine)
        )
        previous_status = self._backend_status
        self._backend_status = status
        if self._backend_status_transition_key(status) == (
            self._backend_status_transition_key(previous_status)
        ):
            return
        recovered_model_path = str(status.get("model_path") or "")
        recovered_device = str(status.get("device") or "")
        if recovered_model_path:
            self._active_model_path = recovered_model_path
        if recovered_device:
            self._device = recovered_device
        self.backend_status_changed.emit(dict(status))
        if status.get("degraded"):
            self.status_changed.emit("Degraded")
        elif previous_status.get("degraded"):
            self.status_changed.emit("Running")

    @staticmethod
    def _backend_status_transition_key(status: dict) -> tuple:
        if not isinstance(status, dict):
            return ()
        recovery = status.get("recovery")
        recovery_state = (
            str(recovery.get("state") or "")
            if isinstance(recovery, dict)
            else ""
        )
        return (
            str(status.get("backend") or ""),
            str(status.get("device") or ""),
            str(status.get("model_path") or ""),
            str(status.get("admission") or ""),
            str(status.get("acceptance") or ""),
            bool(status.get("degraded", False)),
            bool(status.get("policy_managed", False)),
            recovery_state == "recovered",
        )


    # ------------------------------------------------------------------
    # QThread 主体
    # ------------------------------------------------------------------

    def run(self) -> None:
        """线程入口：加载模型 → 打开视频源 → 逐帧推理 → 发射信号。"""
        self._running = True
        self.status_changed.emit("Running")

        # 1. 开启热温看门狗监控
        from yolov8.core.hardware_watchdog import HardwareWatchdog
        HardwareWatchdog.instance().start()

        source = self._source if self._source is not None else 0
        if isinstance(source, str) and source.isdigit():
            source = int(source)

        inference_params = build_inference_params(self._config)
        conf_thresh: float = float(inference_params["conf"])
        iou_thresh:  float = float(inference_params["iou"])
        imgsz:       int   = int(inference_params["imgsz"])
        frame_skip:  int   = self._config.get("video.frame_skip", 0)

        if is_image_source(source):
            image_failed = False
            try:
                self._run_single_image_source(str(source), conf_thresh, iou_thresh, imgsz)
            except Exception as exc:
                image_failed = True
                logger.error("VideoThread: 图片推理失败 — %s", exc, exc_info=True)
                self.error_occurred.emit(f"图片推理错误：{exc}")
                self.status_changed.emit("Error")
            finally:
                self._release_runtime_resources()
                if not image_failed:
                    self.status_changed.emit("Stopped")
            return

        # 2. 加载模型
        try:
            self.load_model()
        except Exception as exc:
            logger.error("VideoThread: 加载模型失败 — %s", exc, exc_info=True)
            self._release_runtime_resources()
            self.error_occurred.emit(f"模型加载失败：{exc}")
            self.status_changed.emit("Error")
            return

        # 3. 打开视频源（基于进程级共享内存拉流管理器）
        source = self._source if self._source is not None else 0
        # 如果 source 是字符串类型的数字（如 "0"），转换为整数
        if isinstance(source, str) and source.isdigit():
            source = int(source)

        from yolov8.core.rtsp_stream_manager import RTSPStreamManager
        self._rtsp_manager = RTSPStreamManager(self._config)
        channel_id = "gui_main_channel"

        # 4. 读取推理配置（优先使用统一配置适配层）
        inference_params = build_inference_params(self._config)
        conf_thresh: float = float(inference_params["conf"])
        iou_thresh:  float = float(inference_params["iou"])
        imgsz:       int   = int(inference_params["imgsz"])
        frame_skip:  int   = self._config.get("video.frame_skip", 0)

        # 启动多进程共享内存拉流
        try:
            self._rtsp_manager.add_stream(
                channel_id=channel_id,
                source=str(source),
                label="GUI_Main_Stream",
                fps_target=30.0
            )
            if not self._rtsp_manager.start_stream(channel_id):
                status_rows = self._rtsp_manager.get_status()
                source_status = next(
                    (row for row in status_rows if row.get("channel_id") == channel_id),
                    {},
                )
                detail = str(source_status.get("error_msg") or "").strip()
                raise ConnectionError(detail or f"RTSPStreamManager 无法启动流: {source}")
        except Exception as exc:
            msg = f"无法打开视频源：{source}。错误: {exc}"
            logger.error("VideoThread: %s", msg)
            self._release_runtime_resources()
            self.error_occurred.emit(msg)
            self.status_changed.emit("Error")
            return

        # 5. 推理循环
        frame_idx    = 0
        fps_timer    = time.time()
        fps_counter  = 0
        current_fps  = 0.0
        _frame_start = time.time()    # FPS 限制用

        # 链路耗时诊断统计变量，消除参数硬编码
        t_read_total = 0.0
        t_infer_total = 0.0
        t_post_total = 0.0
        t_total_start = time.time()
        diagnostic_frames = 0
        last_stream_session = ""
        last_source_frame_id = 0

        try:
            # 拉流管理器负责重连，这里只读取轮询等待时间。
            self._reconnect_delay = float(self._config.get("webcam.retry_interval", 1.0))

            while self._running:
                _frame_start = time.time()
                
                # 动态获取温度看门狗 FPS 限制，计算实时帧等待时长，实现闭环降频
                watchdog_fps = HardwareWatchdog.instance().get_fps_limit()
                max_fps = self._config.get("video.max_fps", 60)
                effective_fps = min(max_fps, watchdog_fps) if watchdog_fps > 0 else max_fps
                _min_frame_time = (1.0 / int(effective_fps)) if (effective_fps and int(effective_fps) > 0) else 0.0

                t_read = 0.0
                t_infer = 0.0
                t_post = 0.0
                t_post_start = time.time()

                t_read_start = time.time()
                # 读取共享内存中的最新帧及其源序号；旧测试管理器仍可走兼容路径。
                (
                    frame,
                    stream_session,
                    source_frame_id,
                    source_timestamp,
                ) = self._read_stream_packet(self._rtsp_manager, channel_id)
                ret = frame is not None
                t_read = time.time() - t_read_start

                if not ret:
                    # 动态获取看门狗和通道重连状态，更新 UI
                    status_list = self._rtsp_manager.get_status()
                    chan_status = next((s for s in status_list if s["channel_id"] == channel_id), None)
                    is_running = chan_status.get("is_running", False) if chan_status else False
                    is_reconnecting = chan_status.get("is_reconnecting", False) if chan_status else False
                    
                    if is_running or is_reconnecting:
                        if is_reconnecting:
                            self.status_changed.emit("Reconnecting")
                            time.sleep(self._reconnect_delay)
                        else:
                            time.sleep(0.05)
                        continue
                    else:
                        logger.info("VideoThread: 视频流已结束且无重连，退出推理循环")
                        break

                if source_frame_id > 0:
                    same_session = stream_session == last_stream_session
                    if same_session and source_frame_id <= last_source_frame_id:
                        if _min_frame_time > 0.0:
                            time.sleep(_min_frame_time)
                        continue
                    last_stream_session = stream_session
                    last_source_frame_id = source_frame_id

                if self._runtime_integrations_enabled:
                    self._buffer_nvr_frame(frame)
                frame_idx += 1
                if frame_skip > 0 and (frame_idx % (frame_skip + 1) != 0):
                    continue

                # 执行推理（使用动态参数如果已设置）
                _conf = self._dyn_conf if self._dyn_conf is not None else conf_thresh
                _iou  = self._dyn_iou  if self._dyn_iou  is not None else iou_thresh
                self._apply_pending_model_reload()
                self._apply_pending_backend_policy_reload()
                t_infer_start = time.time()
                results = self._engine.predict_raw(
                    frame,
                    conf=_conf,
                    iou=_iou,
                    imgsz=imgsz,
                    classes=self._filter_classes,
                    verbose=False,
                )
                self._update_backend_status()
                t_infer = time.time() - t_infer_start
                t_post_start = time.time()
                if not results:
                    self.stats_updated.emit(
                        {
                            "fps": round(current_fps, 1),
                            "count": 0,
                            "class_counts": {},
                            "frame_idx": frame_idx,
                            "timestamp": time.time(),
                            "source_frame_id": source_frame_id,
                            "source_timestamp": source_timestamp,
                            "stream_session_id": stream_session,
                            "model_names": {},
                            "confidences": [],
                        }
                    )
                    continue
                result = results[0]

                # 计算 FPS
                fps_counter += 1
                elapsed = time.time() - fps_timer
                if elapsed >= 1.0:
                    current_fps = fps_counter / elapsed
                    fps_counter = 0
                    fps_timer   = time.time()

                # 构造统计字典（stats 无论是否渲染都需要发射）
                boxes  = result.boxes
                n_dets = len(boxes) if boxes is not None else 0
                names  = result.names or {}
                class_counts: dict[str, int] = {}
                confidences: list[float] = []
                if boxes is not None and boxes.cls is not None:
                    for cls_id in boxes.cls.tolist():
                        label = names.get(int(cls_id), str(int(cls_id)))
                        class_counts[label] = class_counts.get(label, 0) + 1
                if boxes is not None and boxes.conf is not None:
                    confidences = [float(conf) for conf in boxes.conf.tolist()]

                stats = {
                    "fps":          round(current_fps, 1),
                    "count":        n_dets,
                    "class_counts": class_counts,
                    "frame_idx":    frame_idx,
                    "timestamp":    time.time(),
                    "source_frame_id": source_frame_id,
                    "source_timestamp": source_timestamp,
                    "stream_session_id": stream_session,
                    "model_names":  names,
                    "confidences":  confidences,
                }
                self.stats_updated.emit(stats)
                if self._runtime_integrations_enabled:
                    self._feed_mlops_confidences(confidences)

                # ── 引擎挂载与联动 ──────────────────────────────────────
                h, w = frame.shape[:2]
                cam_id_int = 0
                if isinstance(source, int):
                    cam_id_int = source
                elif isinstance(source, str) and source.isdigit():
                    cam_id_int = int(source)

                detections_pixel, detections_norm = self._build_detection_payloads(
                    result,
                    frame,
                )

                # 触发 3D 视觉雷达联动信号（传入原始帧与 2D 检测字典）
                self.detections_ready.emit(frame, detections_pixel)

                if self._runtime_integrations_enabled:
                    self._run_runtime_integrations(
                        detections_pixel=detections_pixel,
                        detections_norm=detections_norm,
                        frame=frame,
                        camera_id=cam_id_int,
                        frame_width=w,
                        frame_height=h,
                    )

                # 仅在需要显示时才渲染带注释帧（set_show_frames(False) 可跳过 plot()）
                if self._show_frames:
                    annotated = result.plot()
                    image = self._bgr_to_qimage(annotated)
                    self.frame_ready.emit(image)

                # FPS 上限控制：若当帧耗时短于最小帧间隔，则 sleep 补齐
                elapsed_frame = time.time() - _frame_start
                if elapsed_frame < _min_frame_time:
                    time.sleep(_min_frame_time - elapsed_frame)

                # 阶段 3 耗时：包括后处理、渲染与外部联动计算
                t_post = time.time() - t_post_start

                t_read_total += t_read
                t_infer_total += t_infer
                t_post_total += t_post
                diagnostic_frames += 1

                # 每 100 帧打印端到端链路耗时诊断分析
                if diagnostic_frames >= 100:
                    t_total_elapsed = time.time() - t_total_start
                    fps_real = diagnostic_frames / t_total_elapsed
                    logger.info(
                        f"[InferenceDiagnostics] 🏁 链路耗时诊断报告 | 实时 FPS: {fps_real:.1f}\n"
                        f"  - 阶段 1 [流读取与解码]: 平均耗时 {t_read_total*1000/diagnostic_frames:.2f} ms\n"
                        f"  - 阶段 2 [YOLO 推理计算]: 平均耗时 {t_infer_total*1000/diagnostic_frames:.2f} ms\n"
                        f"  - 阶段 3 [后处理与联动]: 平均耗时 {t_post_total*1000/diagnostic_frames:.2f} ms\n"
                        f"  - 单帧总计算耗时 (不含降频): {(t_read_total + t_infer_total + t_post_total)*1000/diagnostic_frames:.2f} ms"
                    )
                    t_read_total = 0.0
                    t_infer_total = 0.0
                    t_post_total = 0.0
                    t_total_start = time.time()
                    diagnostic_frames = 0

        except Exception as exc:
            logger.error("VideoThread: 推理异常 — %s", exc, exc_info=True)
            self.error_occurred.emit(f"推理错误：{exc}")
        finally:
            self._release_runtime_resources()
            self.status_changed.emit("Stopped")

    # ------------------------------------------------------------------
    # 私有工具方法
    # ------------------------------------------------------------------

    def _run_single_image_source(self, source: str, conf_thresh: float, iou_thresh: float, imgsz: int) -> None:
        if self._engine is None:
            self.load_model()

        frame = cv2.imread(source)
        if frame is None:
            raise FileNotFoundError(f"Unable to read image source: {source}")

        _conf = self._dyn_conf if self._dyn_conf is not None else conf_thresh
        _iou = self._dyn_iou if self._dyn_iou is not None else iou_thresh
        self._apply_pending_model_reload()
        self._apply_pending_backend_policy_reload()
        results = self._engine.predict_raw(
            frame,
            conf=_conf,
            iou=_iou,
            imgsz=imgsz,
            classes=self._filter_classes,
            verbose=False,
        )
        self._update_backend_status()
        result = results[0] if results else None
        boxes = result.boxes if result is not None else None
        names = result.names if result is not None and result.names else {}
        n_dets = len(boxes) if boxes is not None else 0
        class_counts: dict[str, int] = {}
        confidences: list[float] = []
        if boxes is not None and boxes.cls is not None:
            for cls_id in boxes.cls.tolist():
                label = names.get(int(cls_id), str(int(cls_id)))
                class_counts[label] = class_counts.get(label, 0) + 1
        if boxes is not None and boxes.conf is not None:
            confidences = [float(conf) for conf in boxes.conf.tolist()]

        detections_pixel, detections_norm = self._build_detection_payloads(
            result,
            frame,
        )
        self.detections_ready.emit(frame, detections_pixel)
        if self._runtime_integrations_enabled:
            try:
                self._buffer_nvr_frame(frame)
                self._get_alert_engine().evaluate(detections_norm, cam_id=0)
            except Exception as exc:
                logger.debug("Single-image alert integration failed: %s", exc)

        self.stats_updated.emit(
            {
                "fps": 0.0,
                "count": n_dets,
                "class_counts": class_counts,
                "frame_idx": 1,
                "timestamp": time.time(),
                "model_names": names,
                "confidences": confidences,
            }
        )
        if self._runtime_integrations_enabled:
            self._feed_mlops_confidences(confidences)

        if result is not None and self._show_frames:
            self.frame_ready.emit(self._bgr_to_qimage(result.plot()))

    @staticmethod
    def _feed_mlops_confidences(confidences: list[float]) -> None:
        if not confidences:
            return
        try:
            from yolov8.core.autonomous_mlops import AutonomousMLOps

            runtime = AutonomousMLOps.existing_instance()
            if runtime is not None:
                runtime.record_batch_conf(confidences)
        except Exception as exc:
            logger.debug("MLOps confidence feed failed: %s", exc)

    @staticmethod
    def _bgr_to_qimage(bgr_frame: np.ndarray) -> QImage:
        """将 OpenCV BGR 帧转换为 PySide6 QPixmap。"""
        rgb  = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        img  = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        return img.copy()
