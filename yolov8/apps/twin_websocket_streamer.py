#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/core/twin_websocket_streamer.py — 3D 数字孪生 WebSocket 推流器

职责：
  - 将每帧 YOLO 检测结果从 2D 像素坐标反投影为 3D 厂房世界坐标
  - 以低延迟 JSON 数据包通过 WebSocket 推送给 3D 引擎（Unreal/Unity/Web3D）
  - 3D 引擎端可直接驱动人偶/叉车等仿真实体移动，实现数字孪生实时映射
  - 支持多订阅方同时接收（一路推流可被多个大屏消费）
  - 与已有 twin_sync_engine.py 互补：本模块专注外部 WebSocket 推流，
    twin_sync_engine 专注内部 event_bus 发布

3D 坐标计算原理：
  采用"透视投影反投影 + 地平面约束"方法：
    1. 以目标 bbox 底边中心点为地平面接触点
    2. 结合摄像头标定参数（内参矩阵 K + 外参旋转 R/平移 T）计算 3D 世界坐标
    3. 若未提供标定参数，退化为比例估算（简易模式，仍可驱动 3D 引擎）

JSON 数据包格式（每帧推送一次）::

    {
        "ts": 1712345678.123,
        "cam_id": 0,
        "frame_id": 1234,
        "entities": [
            {
                "id": "track_001",
                "class": "person",
                "conf": 0.92,
                "bbox_px": [x1, y1, x2, y2],
                "pos_3d": {"x": 3.14, "y": 0.0, "z": 7.28},  # 米
                "size_3d": {"w": 0.6, "h": 1.7, "d": 0.3}
            }
        ],
        "summary": {"total": 3, "person": 2, "forklift": 1}
    }

严禁引入任何 Qt/GUI 依赖。
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from yolov8.core.protocol_runtime_config import twin_streamer_defaults

logger = logging.getLogger(__name__)

# WebSocket 库可选导入
try:
    from websockets.server import serve as ws_serve

    _WS_AVAILABLE = True
except ImportError:
    _WS_AVAILABLE = False
    logger.warning(
        "[TwinStreamer] websockets 库未安装，请执行: pip install websockets\n"
        "3D 数字孪生推流功能将不可用。"
    )


# ── 摄像头标定参数 ────────────────────────────────────────────────────────────


@dataclass
class CameraCalibration:
    """
    摄像头标定参数（简化版，适合工厂顶置固定摄像头场景）。

    使用 OpenCV calibrateCamera() 获取 K, dist, rvec, tvec 后填入即可。
    若全部为 None，则退化为比例估算模式。
    """

    # 图像分辨率
    img_width: int = 1920
    img_height: int = 1080

    # 内参矩阵 K（3x3 numpy array 或 None）
    K: Optional[Any] = None

    # 畸变系数（1x5，用于 undistort，可选）
    dist: Optional[Any] = None

    # 外参：旋转向量 rvec（3x1）和平移向量 tvec（3x1）
    rvec: Optional[Any] = None
    tvec: Optional[Any] = None

    # 摄像头安装高度（米），用于地平面约束
    cam_height_m: float = 4.0

    # 比例估算模式下的参考尺度（地面范围：宽 x 深，米）
    ground_w_m: float = 30.0
    ground_d_m: float = 20.0

    # 自适应数字孪生物体高度与尺寸估算先验（单位：米）
    height_priors: Dict[str, float] = field(default_factory=dict)
    size_priors: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)

    @staticmethod
    def _load_global_config():
        try:
            from yolov8.utils.common.env_config import get_config_manager

            return get_config_manager()
        except Exception:
            try:
                from yolov8.utils.config import get_config_manager

                return get_config_manager()
            except Exception:
                return None

    @staticmethod
    def _load_default_config_val(key_path: str, default: Any = None) -> Any:
        import yaml
        from pathlib import Path

        possible_paths = [
            Path("config.yaml"),
            Path("yolov8/config.yaml"),
            Path(__file__).parent.parent / "config.yaml",
            Path(__file__).parent.parent.parent / "config.yaml",
        ]
        for path in possible_paths:
            if path.exists():
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        data = yaml.safe_load(f)
                        if not data:
                            continue
                        curr = data
                        for part in key_path.split("."):
                            if isinstance(curr, dict) and part in curr:
                                curr = curr[part]
                            else:
                                curr = None
                                break
                        if curr is not None:
                            return curr
                except Exception as exc:
                    logger.debug(
                        "Twin streamer config lookup failed for %s in %s: %s",
                        key_path,
                        path,
                        exc,
                    )
        return default

    @classmethod
    def from_config(cls, cfg=None, cam_id: int = 0) -> "CameraCalibration":
        """从 config.yaml 加载标定参数（若未配置则使用默认值）。"""
        if cfg is None:
            cfg = cls._load_global_config()

        def g(key, default):
            if cfg is None:
                return default
            try:
                val = cfg.get(key, default=default)
            except TypeError:
                val = cfg.get(key, default)
            return default if val is None else val

        height_p = g("twin_streamer.height_priors", None)
        if not height_p:
            height_p = cls._load_default_config_val("twin_streamer.height_priors", {})

        size_p = g("twin_streamer.size_priors", None)
        if not size_p:
            size_p = cls._load_default_config_val("twin_streamer.size_priors", {})

        size_p_tuples = {}
        if isinstance(size_p, dict):
            for k, v in size_p.items():
                if isinstance(v, (list, tuple)) and len(v) >= 3:
                    size_p_tuples[k] = (float(v[0]), float(v[1]), float(v[2]))

        prefix = f"camera_calibration.cam_{cam_id}"
        return cls(
            img_width=int(g(f"{prefix}.width", 1920)),
            img_height=int(g(f"{prefix}.height", 1080)),
            cam_height_m=float(g(f"{prefix}.height_m", 4.0)),
            ground_w_m=float(g(f"{prefix}.ground_w_m", 30.0)),
            ground_d_m=float(g(f"{prefix}.ground_d_m", 20.0)),
            height_priors=height_p,
            size_priors=size_p_tuples,
        )


# ── 推流器配置 ────────────────────────────────────────────────────────────────


@dataclass
class StreamerConfig:
    host: str = ""
    port: int = 0
    max_fps: float = 0.0  # 推流最大帧率（3D引擎一般 10Hz 足够）
    max_clients: int = 0  # 最大同时订阅方数
    compress: bool = False  # 是否启用 JSON 压缩（gzip）
    shutdown_timeout_sec: float = 0.0

    @classmethod
    def from_config(cls, cfg=None) -> "StreamerConfig":
        defaults = twin_streamer_defaults(cfg)
        configured_timeout = None
        if cfg is not None:
            try:
                configured_timeout = cfg.get(
                    "twin_streamer.shutdown_timeout_sec", default=None
                )
            except TypeError:
                configured_timeout = cfg.get(
                    "twin_streamer.shutdown_timeout_sec", None
                )
        if configured_timeout is None:
            configured_timeout = twin_streamer_defaults().get("shutdown_timeout_sec")
        shutdown_timeout_sec = float(configured_timeout or 0.0)
        if shutdown_timeout_sec <= 0:
            raise ValueError("twin_streamer.shutdown_timeout_sec must be positive")
        return cls(
            host=str(defaults.get("host") or ""),
            port=int(defaults.get("port") or 0),
            max_fps=float(defaults.get("max_fps") or 0.0),
            max_clients=int(defaults.get("max_clients") or 0),
            compress=bool(defaults.get("compress")),
            shutdown_timeout_sec=shutdown_timeout_sec,
        )


# ── 3D 坐标计算器 ─────────────────────────────────────────────────────────────


class Projector3D:
    """
    2D 像素坐标 → 3D 世界坐标投影器。

    支持两种模式：
      1. 透视反投影模式（提供了摄像头标定参数时）
      2. 比例估算模式（未提供标定参数时的退化方案，支持基于已知尺度目标的自校准）
    """

    def __init__(self, calib: CameraCalibration) -> None:
        self._calib = calib
        self._use_full_calib = (
            calib.K is not None and calib.rvec is not None and calib.tvec is not None
        )
        self._auto_scale_factor = 1.0
        self._calibration_samples = []
        self._calibration_lock = threading.Lock()

        if self._use_full_calib:
            logger.info("[Projector3D] 使用完整标定参数模式（透视反投影）")
        else:
            logger.info(
                "[Projector3D] 使用比例估算模式（支持基于已知目标的自校准比例因子）"
            )

    def pixel_to_world(
        self, px: float, py: float, bbox_h_px: float = 0.0
    ) -> Dict[str, float]:
        """
        将 2D 像素坐标（bbox 底边中心）转换为 3D 世界坐标。

        Args:
            px:       x 像素坐标（bbox 底边中心 x）
            py:       y 像素坐标（bbox 底边中心 y）
            bbox_h_px: bbox 高度（像素，用于估算目标尺寸）

        Returns:
            {"x": float, "y": float, "z": float}（米）
        """
        if self._use_full_calib:
            return self._full_backproject(px, py)
        else:
            return self._ratio_estimate(px, py, bbox_h_px)

    def _full_backproject(self, px: float, py: float) -> Dict[str, float]:
        """使用内参+外参做完整透视反投影（地平面约束 Y=0）。"""
        try:
            K = np.array(self._calib.K, dtype=np.float64)
            rvec = np.array(self._calib.rvec, dtype=np.float64).flatten()
            tvec = np.array(self._calib.tvec, dtype=np.float64).flatten()

            import cv2

            R, _ = cv2.Rodrigues(rvec)

            # 逆投影：像素 → 相机坐标系归一化方向向量
            # p_cam = K^{-1} * [px, py, 1]^T
            K_inv = np.linalg.inv(K)
            p_img = np.array([px, py, 1.0])
            d_cam = K_inv @ p_img  # 方向向量（相机坐标系）

            # 世界坐标系：地平面 Z_world = 0（Y_world 为高度轴）
            # 射线：P_world = R^T * (s * d_cam - tvec)
            # 约束：P_world[1] = 0 → 求 s
            Rt = R.T
            d_world = Rt @ d_cam
            t_world = Rt @ (-tvec)

            # d_world[1] * s + t_world[1] = 0 → s = -t_world[1] / d_world[1]
            if abs(d_world[1]) < 1e-8:
                return {"x": 0.0, "y": 0.0, "z": 0.0}

            s = -t_world[1] / d_world[1]
            p_world = s * d_world + t_world

            return {
                "x": round(float(p_world[0]), 3),
                "y": round(float(p_world[1]), 3),
                "z": round(float(p_world[2]), 3),
            }
        except Exception as exc:
            logger.debug(f"[Projector3D] 透视反投影失败，退化到比例估算: {exc}")
            return self._ratio_estimate(px, py, 0)

    def _ratio_estimate(
        self, px: float, py: float, bbox_h_px: float
    ) -> Dict[str, float]:
        """
        自适应校正比例估算（无标定参数时使用）。
        将像素位置线性映射到地面范围并结合自校准缩放比。
        """
        c = self._calib
        norm_x = px / max(c.img_width, 1)
        norm_z = py / max(c.img_height, 1)

        with self._calibration_lock:
            factor = self._auto_scale_factor

        world_x = (norm_x - 0.5) * c.ground_w_m * factor
        world_z = norm_z * c.ground_d_m * factor

        return {
            "x": round(world_x, 3),
            "y": 0.0,  # 地面约束
            "z": round(world_z, 3),
        }

    def auto_calibrate_from_detections(self, detections: List[dict]) -> None:
        """
        利用已知真实高度的目标的图像高度，动态校正 3D 反投影尺度比例。
        """
        if self._use_full_calib:
            return

        priors = self._calib.height_priors
        if not priors:
            priors = self._calib._load_default_config_val(
                "twin_streamer.height_priors", {}
            )

        c = self._calib
        new_factors = []

        for det in detections:
            cls = str(det.get("class_name", det.get("class", ""))).lower()
            if cls in priors:
                bbox = det.get("bbox", det.get("xyxy", None))
                if bbox is not None:
                    h_px = float(bbox[3] - bbox[1])
                    if h_px > 30.0:
                        real_h = float(priors[cls])
                        # 假定在中心焦距下的物理映射，估算目标的物理深度
                        est_focal = c.img_height * 0.8
                        target_dist = (real_h * est_focal) / h_px

                        # 计算目前估计比例下的物理距离
                        px_norm = (bbox[0] + bbox[2]) / 2.0 / c.img_width
                        py_norm = bbox[3] / c.img_height
                        curr_x = (px_norm - 0.5) * c.ground_w_m
                        curr_z = py_norm * c.ground_d_m
                        curr_dist = (curr_x**2 + curr_z**2 + c.cam_height_m**2) ** 0.5

                        if curr_dist > 0.1:
                            factor = target_dist / curr_dist
                            # 限制修正因子的范围，保证数值稳定
                            if 0.25 <= factor <= 4.0:
                                new_factors.append(factor)

        if new_factors:
            with self._calibration_lock:
                self._calibration_samples.extend(new_factors)
                if len(self._calibration_samples) > 40:
                    self._calibration_samples = self._calibration_samples[-40:]
                self._auto_scale_factor = sum(self._calibration_samples) / len(
                    self._calibration_samples
                )
                logger.debug(
                    f"[Projector3D] 投影自适应校正比例系数更新: {self._auto_scale_factor:.3f}"
                )

    def estimate_size_3d(
        self, bbox_w_px: float, bbox_h_px: float, cls: str = "unknown"
    ) -> Dict[str, float]:
        """
        用 bbox 尺寸估算目标的 3D 尺寸（结合类别先验比例）。
        """
        priors = self._calib.size_priors
        if not priors:
            raw_size_priors = self._calib._load_default_config_val(
                "twin_streamer.size_priors", {}
            )
            priors = {}
            if isinstance(raw_size_priors, dict):
                for k, v in raw_size_priors.items():
                    if isinstance(v, (list, tuple)) and len(v) >= 3:
                        priors[k] = (float(v[0]), float(v[1]), float(v[2]))

        cls_lower = cls.lower()
        if cls_lower in priors:
            w, h, d = priors[cls_lower]
            return {"w": w, "h": h, "d": d}

        c = self._calib
        # 归一化 bbox 尺寸
        norm_w = bbox_w_px / max(c.img_width, 1)
        norm_h = bbox_h_px / max(c.img_height, 1)
        return {
            "w": round(norm_w * c.ground_w_m, 2),
            "h": round(norm_h * c.cam_height_m * 1.5, 2),
            "d": round(norm_w * c.ground_d_m * 0.5, 2),
        }


# ── 数字孪生 WebSocket 推流器主体 ─────────────────────────────────────────────


class TwinWebSocketStreamer:
    """
    3D 数字孪生 WebSocket 推流服务（线程安全，单例友好）。

    工作流程：
      1. start() 启动 asyncio WebSocket 服务（独立线程）
      2. 每帧推理完成后调用 push_frame(detections, cam_id)
      3. 推流器将检测结果转换为 3D 坐标并广播给所有已连接的 3D 引擎客户端
      4. 客户端（Web3D / Unity / Unreal）接收 JSON 包并驱动场景中的实体移动
    """

    _instance: Optional["TwinWebSocketStreamer"] = None
    _inst_lock = threading.Lock()

    @classmethod
    def instance(cls, **kwargs) -> "TwinWebSocketStreamer":
        with cls._inst_lock:
            if cls._instance is None:
                cls._instance = cls(**kwargs)
            return cls._instance

    @classmethod
    def shutdown_instance(cls) -> None:
        """Stop and release the singleton without creating it during shutdown."""
        with cls._inst_lock:
            instance = cls._instance
            cls._instance = None
        if instance is not None:
            instance.stop()

    def __init__(self, cfg=None) -> None:
        self._cfg = cfg
        self._config = StreamerConfig.from_config(cfg)
        self._calibs: Dict[int, CameraCalibration] = {}  # cam_id → 标定参数
        self._projectors: Dict[int, Projector3D] = {}

        # WebSocket 状态
        self._clients: Set[Any] = set()
        self._client_lock = threading.Lock()
        self._running = False

        # asyncio 事件循环（独立线程）
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._shutdown_event: Optional[asyncio.Event] = None
        self._server_thread: Optional[threading.Thread] = None

        # 帧率限速
        self._min_interval = 1.0 / max(self._config.max_fps, 0.1)
        self._last_push_ts = 0.0
        self._frame_id = 0

        logger.info(
            f"[TwinStreamer] 初始化完成 | "
            f"ws://{self._config.host}:{self._config.port} | "
            f"max_fps={self._config.max_fps}"
        )

    # ------------------------------------------------------------------
    # 公开 API：标定配置
    # ------------------------------------------------------------------

    def set_calibration(self, cam_id: int, calib: CameraCalibration) -> None:
        """为指定摄像头设置标定参数。"""
        self._calibs[cam_id] = calib
        self._projectors[cam_id] = Projector3D(calib)
        logger.info(f"[TwinStreamer] 摄像头 {cam_id} 标定参数已设置")

    def get_projector(self, cam_id: int) -> Projector3D:
        """获取投影器（不存在时用默认参数创建）。"""
        if cam_id not in self._projectors:
            calib = CameraCalibration.from_config(self._cfg, cam_id)
            self._projectors[cam_id] = Projector3D(calib)
        return self._projectors[cam_id]

    # ------------------------------------------------------------------
    # 公开 API：服务器生命周期
    # ------------------------------------------------------------------

    def start(self) -> bool:
        """
        启动后台 WebSocket 推流服务。

        Returns:
            True = 启动成功（WebSocket 可用）
            False = WebSocket 库缺失，已降级运行
        """
        if not _WS_AVAILABLE:
            logger.warning("[TwinStreamer] websockets 未安装，推流服务未启动")
            return False
        if self._running:
            return True

        self._running = True
        self._server_thread = threading.Thread(
            target=self._run_server_in_thread,
            name="TwinWSServer",
            daemon=True,
        )
        self._server_thread.start()
        logger.info(
            f"[TwinStreamer] ✅ WebSocket 推流服务已启动 "
            f"ws://{self._config.host}:{self._config.port}"
        )
        return True

    def stop(self) -> None:
        """停止推流服务。"""
        self._running = False
        loop = self._loop
        shutdown_event = self._shutdown_event
        if loop and loop.is_running() and shutdown_event is not None:
            loop.call_soon_threadsafe(shutdown_event.set)
        server_thread = self._server_thread
        if server_thread:
            try:
                server_thread.join(timeout=self._config.shutdown_timeout_sec)
            except Exception as exc:
                logger.warning("Failed to join twin streamer server thread: %s", exc)
            if server_thread.is_alive():
                logger.warning("Twin streamer server did not stop before the timeout")
            else:
                self._server_thread = None
        logger.info("[TwinStreamer] 推流服务已停止")

    @property
    def client_count(self) -> int:
        with self._client_lock:
            return len(self._clients)

    # ------------------------------------------------------------------
    # 公开 API：推送帧数据（推理层调用）
    # ------------------------------------------------------------------

    def push_frame(
        self,
        detections: List[dict],
        cam_id: int = 0,
        frame_w: int = 1920,
        frame_h: int = 1080,
    ) -> None:
        """
        将当前帧的检测结果转换为 3D 坐标并广播给所有客户端。

        Args:
            detections: YOLO 检测结果列表，每项需含：
                          class_name / conf / bbox (x1,y1,x2,y2) / track_id（可选）
            cam_id:     摄像头 ID
            frame_w:    帧宽度（像素）
            frame_h:    帧高度（像素）
        """
        # FPS 限速
        now = time.time()
        if now - self._last_push_ts < self._min_interval:
            return
        self._last_push_ts = now
        self._frame_id += 1

        # 无客户端则跳过转换开销
        with self._client_lock:
            if not self._clients:
                return

        projector = self.get_projector(cam_id)
        try:
            projector.auto_calibrate_from_detections(detections)
        except Exception as e:
            logger.debug(f"[TwinStreamer] 3D投影自适应校正比例计算失败: {e}")
        entities = []
        summary: Dict[str, int] = {}

        for det in detections:
            cls = str(det.get("class_name", det.get("class", "unknown")))
            conf = float(det.get("conf", det.get("confidence", 0.0)))
            bbox = det.get("bbox", det.get("xyxy", None))
            tid = str(det.get("track_id", det.get("id", f"obj_{len(entities)}")))

            if bbox is None:
                continue
            x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
            cx_px = (x1 + x2) / 2.0  # bbox 中心 x
            by_px = y2  # bbox 底部 y（地面接触点）
            bw_px = x2 - x1
            bh_px = y2 - y1

            pos_3d = projector.pixel_to_world(cx_px, by_px, bh_px)
            size_3d = projector.estimate_size_3d(bw_px, bh_px, cls)

            entities.append(
                {
                    "id": tid,
                    "class": cls,
                    "conf": round(conf, 3),
                    "bbox_px": [round(x1), round(y1), round(x2), round(y2)],
                    "pos_3d": pos_3d,
                    "size_3d": size_3d,
                }
            )
            summary[cls] = summary.get(cls, 0) + 1

        summary["total"] = len(entities)

        packet = {
            "ts": round(now, 3),
            "cam_id": cam_id,
            "frame_id": self._frame_id,
            "entities": entities,
            "summary": summary,
        }

        self._broadcast(packet)

    # ------------------------------------------------------------------
    # 内部：WebSocket 服务器
    # ------------------------------------------------------------------

    def _run_server_in_thread(self) -> None:
        """在独立线程中运行 asyncio 事件循环。"""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._shutdown_event = asyncio.Event()
        if not self._running:
            self._shutdown_event.set()
        try:
            self._loop.run_until_complete(self._serve())
        except Exception as exc:
            logger.error(f"[TwinStreamer] 服务器异常: {exc}")
        finally:
            self._loop.close()
            self._shutdown_event = None
            self._loop = None

    async def _serve(self) -> None:
        async with ws_serve(
            self._ws_handler,
            self._config.host,
            self._config.port,
            max_size=10 * 1024 * 1024,
        ):
            await self._shutdown_event.wait()

    async def _ws_handler(self, websocket, path=None) -> None:
        """处理新 WebSocket 连接。"""
        with self._client_lock:
            if len(self._clients) >= self._config.max_clients:
                await websocket.close(code=1008, reason="max_clients reached")
                return
            self._clients.add(websocket)

        logger.info(
            f"[TwinStreamer] 新客户端连接: {websocket.remote_address} "
            f"（当前共 {self.client_count} 个客户端）"
        )
        try:
            async for _ in websocket:
                pass  # 忽略客户端发来的消息（只读模式）
        except Exception as exc:
            logger.debug("Twin streamer websocket client disconnected: %s", exc)
        finally:
            with self._client_lock:
                self._clients.discard(websocket)
            logger.info(f"[TwinStreamer] 客户端断开: {websocket.remote_address}")

    def _broadcast(self, packet: dict) -> None:
        """向所有已连接客户端广播 JSON 数据包。"""
        if not _WS_AVAILABLE or self._loop is None:
            return
        msg = json.dumps(packet, ensure_ascii=False)

        async def _send_all():
            with self._client_lock:
                clients = list(self._clients)
            dead = []
            for ws in clients:
                try:
                    await ws.send(msg)
                except Exception:
                    dead.append(ws)
            if dead:
                with self._client_lock:
                    for ws in dead:
                        self._clients.discard(ws)

        if self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(_send_all(), self._loop)


__all__ = [
    "TwinWebSocketStreamer",
    "StreamerConfig",
    "CameraCalibration",
    "Projector3D",
]
