#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
摄像头数据加载器 (Camera Data Loader)
支持实时摄像头流采集，带自动重连机制，
所有配置参数均从 config.yaml 中动态读取。
"""

import cv2
import time
import logging
from typing import Iterator, Optional, Union, Tuple

from yolov8.core.interfaces import AbstractDataLoader

logger = logging.getLogger(__name__)


class CameraDataLoader(AbstractDataLoader):
    """
    实时摄像头数据加载器。

    支持：
    - 多摄像头设备选择
    - 分辨率与 FPS 配置
    - 自动断线重连

    每次迭代产出标准帧字典：
        {"frame_id": int, "source": str, "raw": np.ndarray, "timestamp": float}
    """

    def __init__(
        self,
        device: Union[int, str] = 0,
        config=None,
        logger: Optional[logging.Logger] = None,
    ):
        """
        初始化摄像头加载器。

        Args:
            device: 摄像头设备 ID（通常为整数）。
            config: ConfigManager 实例；为 None 时自动从全局获取。
            logger: 日志记录器。
        """
        self._logger = logger or logging.getLogger(__name__)
        self._device_id = int(device)
        self._source_name = f"camera:{self._device_id}"

        # 获取配置
        if config is None:
            from yolov8.utils.config import get_config_manager
            config = get_config_manager()
        self._config = config

        # 读取摄像头配置
        self._target_res: Tuple[int, int] = tuple(config.get("webcam.resolution", [640, 480]))
        self._target_fps: int = config.get("webcam.fps", 30)
        self._max_reconnect_attempts = max(
            1,
            int(config.get("webcam.max_retries", 3)),
        )
        self._retry_interval = max(
            0.0,
            float(config.get("webcam.retry_interval", 1.0)),
        )
        
        self._cap = None
        self._frame_id = 0
        
        # 尝试首次打开
        self._open_camera()

    def _open_camera(self) -> bool:
        """尝试打开并配置摄像头。"""
        if self._cap is not None:
            self._cap.release()

        self._logger.info(f"正在尝试打开摄像头: {self._source_name}")
        try:
            self._cap = cv2.VideoCapture(self._device_id)
        except Exception as exc:
            self._logger.error(f"VideoCapture 创建异常: {exc}")
            self._cap = None
            return False

        if self._cap is None or not self._cap.isOpened():
            if self._cap is not None:
                self._cap.release()
            self._cap = None
            self._logger.error(f"无法打开摄像头: {self._source_name}")
            return False

        # 设置参数
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._target_res[0])
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._target_res[1])
        self._cap.set(cv2.CAP_PROP_FPS, self._target_fps)

        # 验证实际设置结果
        actual_w = self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_h = self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        actual_fps = self._cap.get(cv2.CAP_PROP_FPS)

        self._logger.info(
            f"摄像头 {self._source_name} 已激活: "
            f"实际分辨率={int(actual_w)}x{int(actual_h)}, FPS={actual_fps}"
        )
        return True

    # ------------------------------------------------------------------
    # AbstractDataLoader 接口实现
    # ------------------------------------------------------------------

    def __iter__(self) -> Iterator[dict]:
        """对于实时流，迭代器只是简单返回自身。"""
        return self

    def __next__(self) -> dict:
        """捕获下一帧。如果捕获失败，尝试重连。"""
        reconnect_count = 0
        
        while reconnect_count < self._max_reconnect_attempts:
            if not self.is_opened() and not self._open_camera():
                reconnect_count += 1
                if reconnect_count < self._max_reconnect_attempts:
                    time.sleep(self._retry_interval)
                continue

            ret, frame = self._cap.read()
            
            if ret:
                frame_dict = {
                    "frame_id": self._frame_id,
                    "source": self._source_name,
                    "raw": frame,
                    "timestamp": time.time(),
                }
                self._frame_id += 1
                return frame_dict
            
            # 读取失败，尝试重连
            reconnect_count += 1
            self._logger.warning(
                f"摄像头读取失败 (尝试 {reconnect_count}/{self._max_reconnect_attempts})..."
            )
            if reconnect_count < self._max_reconnect_attempts:
                time.sleep(self._retry_interval)
                self._open_camera()

        self._logger.critical(f"摄像头 {self._source_name} 彻底失去连接。")
        raise StopIteration

    def __len__(self) -> int:
        """返回当前已产出的帧数。"""
        return self._frame_id

    def release(self) -> None:
        """释放摄像头资源。"""
        if self._cap and self._cap.isOpened():
            self._cap.release()
            self._logger.info(f"摄像头已释放: {self._source_name}")
        self._cap = None

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------

    def is_opened(self) -> bool:
        """检查摄像头是否正处于开启状态。"""
        return self._cap is not None and self._cap.isOpened()
