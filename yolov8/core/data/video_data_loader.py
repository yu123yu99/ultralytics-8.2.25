#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视频文件数据加载器 (Video File Data Loader)
读取本地视频文件，支持跳帧采样，
所有配置参数均从 config.yaml 中动态读取。
"""

import cv2
import time
import logging
from pathlib import Path
from typing import Iterator, Optional, Union

from yolov8.core.interfaces import AbstractDataLoader

logger = logging.getLogger(__name__)


class VideoFileDataLoader(AbstractDataLoader):
    """
    本地视频文件数据加载器。

    支持：
    - .mp4, .avi, .mov, .mkv 等常见视频格式
    - 支持跳帧（skip_frames）

    每次迭代产出标准帧字典：
        {"frame_id": int, "source": str, "raw": np.ndarray, "timestamp": float}
    """

    def __init__(
        self,
        video_path: Union[str, Path],
        config=None,
        logger: Optional[logging.Logger] = None,
    ):
        """
        初始化视频加载器。

        Args:
            video_path: 视频文件路径。
            config: ConfigManager 实例；为 None 时自动从全局获取。
            logger: 日志记录器。
        """
        self._logger = logger or logging.getLogger(__name__)
        self._video_path = str(Path(video_path).resolve())

        # 获取配置
        if config is None:
            from yolov8.utils.config import get_config_manager
            config = get_config_manager()
        self._config = config

        # 读取视频专属配置
        self._skip_frames: int = config.get("video.skip_frames", 0)

        # 初始化 OpenCV Capture
        try:
            self._cap = cv2.VideoCapture(self._video_path)
        except Exception as exc:
            raise IOError(f"VideoCapture 初始化异常: {self._video_path}") from exc
        if not self._cap.isOpened():
            self._cap.release()
            raise IOError(f"无法打开视频文件: {self._video_path}")

        # 获取视频元数据
        self._total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._fps = self._cap.get(cv2.CAP_PROP_FPS)

        self._frame_count = 0  # 当前处理的帧计数（包含跳过的）
        self._output_id = 0    # 产出的帧序号
        
        self._logger.info(
            f"VideoFileDataLoader 初始化完成: {self._video_path} "
            f"({self._total_frames} 帧, {self._fps:.2f} FPS, 跳帧={self._skip_frames})"
        )

    # ------------------------------------------------------------------
    # AbstractDataLoader 接口实现
    # ------------------------------------------------------------------

    def __iter__(self) -> Iterator[dict]:
        """重置视频到开头并返回自身。"""
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._frame_count = 0
        self._output_id = 0
        return self

    def __next__(self) -> dict:
        """读取并跳过指定帧数，产出标准帧字典。"""
        while True:
            ret, frame = self._cap.read()
            if not ret:
                raise StopIteration

            self._frame_count += 1
            
            # 判断是否需要跳过该帧
            # skip_frames=0 时全部都要，skip_frames=2 时每3帧产出1帧 (取第1, 4, 7...)
            if self._skip_frames > 0 and (self._frame_count - 1) % (self._skip_frames + 1) != 0:
                continue

            frame_dict = {
                "frame_id": self._output_id,
                "source": self._video_path,
                "raw": frame,
                "timestamp": time.time(),
            }
            self._output_id += 1
            return frame_dict

    def __len__(self) -> int:
        """返回预计产出的总帧数（考虑跳帧影响）。"""
        if self._skip_frames <= 0:
            return self._total_frames
        return (self._total_frames + self._skip_frames) // (self._skip_frames + 1)

    def release(self) -> None:
        """关闭视频文件。"""
        if self._cap.isOpened():
            self._cap.release()
            self._logger.debug(f"已释放视频资源: {self._video_path}")

    # ------------------------------------------------------------------
    # 额外工具方法
    # ------------------------------------------------------------------

    def get_video_info(self) -> dict:
        """返回视频元数据（供 UI 展示用）。"""
        return {
            "path": self._video_path,
            "fps": self._fps,
            "total_frames": self._total_frames,
            "width": int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "codec": int(self._cap.get(cv2.CAP_PROP_FOURCC)),
        }
