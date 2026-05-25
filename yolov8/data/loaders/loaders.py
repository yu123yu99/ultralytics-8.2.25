#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据加载器实现 (Data Loaders Implementation)
由数据管道智能体维护 — 2026-02-21

实现三种数据源加载器：
  - ImageLoader  : 本地图片/图片目录
  - VideoLoader  : 本地视频文件
  - CameraLoader : 实时摄像头流

所有加载器均遵循 AbstractDataLoader 迭代器协议，
产出标准帧字典 {frame_id, source, raw, timestamp}。

约束：
  - 严禁引入模型推理或训练逻辑（禁止 model.predict()、torch.no_grad()）
  - 所有路径、索引、重试参数均从 ConfigManager 读取
"""

import logging
import time
from pathlib import Path
from typing import Iterator, List

import cv2
import numpy as np

from yolov8.core.interfaces import AbstractDataLoader
from yolov8.utils.config import ConfigManager, get_config

logger = logging.getLogger(__name__)

# 支持的图片扩展名（从 config 读取；此处作为静态后备）
_DEFAULT_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def _get_image_extensions(cfg: ConfigManager) -> set:
    """从配置读取支持的图片扩展名集合。"""
    exts = cfg.get("data_pipeline.image.extensions", default=list(_DEFAULT_IMAGE_EXTENSIONS))
    return {e.lower() for e in exts}


# =============================================================================
# ImageLoader — 本地图片 / 图片目录加载器
# =============================================================================

class ImageLoader(AbstractDataLoader):
    """
    从本地文件系统加载图片。

    支持：
      - 单张图片路径（.jpg / .png / .bmp / .tiff 等）
      - 图片目录路径（可选递归扫描子目录）

    帧字典格式：
      {frame_id: int, source: str, raw: np.ndarray (BGR, HWC, uint8), timestamp: float}
    """

    def __init__(self, cfg: ConfigManager, source: str) -> None:
        """
        初始化 ImageLoader。

        Args:
            cfg:    ConfigManager 实例，用于读取扩展名、递归扫描等配置。
            source: 单张图片路径或图片目录路径。
        """
        self.cfg = cfg
        self.source = source
        self._exts = _get_image_extensions(cfg)
        self._recursive = cfg.get("data_pipeline.image.recursive_scan", default=True)
        self._files: List[Path] = self._collect_files(Path(source))
        self._idx: int = 0

        logger.info(
            f"[ImageLoader] 初始化完成: source={source}, "
            f"文件数={len(self._files)}, 递归={self._recursive}"
        )

    def _collect_files(self, root: Path) -> List[Path]:
        """收集图片文件列表。"""
        if not root.exists():
            logger.warning(f"[ImageLoader] 路径不存在: {root}")
            return []

        if root.is_file():
            if root.suffix.lower() in self._exts:
                return [root]
            logger.warning(f"[ImageLoader] 不支持的文件类型: {root.suffix}")
            return []

        # 目录模式
        pattern = "**/*" if self._recursive else "*"
        files = sorted(
            p for p in root.glob(pattern)
            if p.is_file() and p.suffix.lower() in self._exts
        )
        if not files:
            logger.warning(f"[ImageLoader] 目录中未找到图片: {root}")
        return files

    # -------------------------------------------------------------------------
    # 迭代器协议
    # -------------------------------------------------------------------------

    def __iter__(self) -> Iterator[dict]:
        self._idx = 0
        return self

    def __next__(self) -> dict:
        while self._idx < len(self._files):
            path = self._files[self._idx]
            self._idx += 1
            frame = cv2.imread(str(path))
            if frame is None:
                logger.warning(f"[ImageLoader] 无法读取图片，已跳过: {path}")
                continue
            return {
                "frame_id": self._idx - 1,
                "source":   str(path),
                "raw":      frame,
                "timestamp": time.time(),
            }
        raise StopIteration

    def __len__(self) -> int:
        return len(self._files)

    def release(self) -> None:
        """图片加载器无需释放资源（已通过文件系统直接读取）。"""
        logger.debug("[ImageLoader] release() 调用（无资源需要释放）")


# =============================================================================
# VideoLoader — 本地视频文件加载器
# =============================================================================

class VideoLoader(AbstractDataLoader):
    """
    从本地视频文件按帧加载图像。

    支持：.mp4 / .avi / .mov / .mkv / .flv / .wmv

    帧字典格式与 ImageLoader 相同。
    """

    _SUPPORTED_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv"}

    def __init__(self, cfg: ConfigManager, video_path: str) -> None:
        """
        初始化 VideoLoader。

        Args:
            cfg:        ConfigManager 实例。
            video_path: 视频文件路径。

        Raises:
            FileNotFoundError: 视频文件不存在时。
            ValueError:        文件格式不支持时。
            RuntimeError:      cv2.VideoCapture 无法打开视频时。
        """
        self.cfg = cfg
        self.video_path = video_path
        path = Path(video_path)

        if not path.exists():
            raise FileNotFoundError(f"[VideoLoader] 视频文件不存在: {video_path}")
        if path.suffix.lower() not in self._SUPPORTED_EXTS:
            raise ValueError(
                f"[VideoLoader] 不支持的视频格式: {path.suffix}，"
                f"支持: {self._SUPPORTED_EXTS}"
            )

        self._cap = cv2.VideoCapture(video_path)
        if not self._cap.isOpened():
            raise RuntimeError(f"[VideoLoader] 无法打开视频: {video_path}")

        self._frame_id: int = 0
        self._total_frames: int = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # 从配置读取跳帧数
        self._skip_frames: int = cfg.get("video.skip_frames", default=0)

        logger.info(
            f"[VideoLoader] 初始化完成: path={video_path}, "
            f"总帧数={self._total_frames}, 跳帧={self._skip_frames}"
        )

    def __iter__(self) -> Iterator[dict]:
        self._frame_id = 0
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return self

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    def __next__(self) -> dict:
        # 跳帧处理
        for _ in range(self._skip_frames):
            ret, _ = self._cap.read()
            if not ret:
                self.release()
                raise StopIteration
            self._frame_id += 1

        ret, frame = self._cap.read()
        if not ret:
            self.release()
            raise StopIteration

        result = {
            "frame_id":  self._frame_id,
            "source":    self.video_path,
            "raw":       frame,
            "timestamp": time.time(),
        }
        self._frame_id += 1
        return result

    def __len__(self) -> int:
        return self._total_frames

    def release(self) -> None:
        """释放 VideoCapture 资源，必须调用。"""
        if self._cap and self._cap.isOpened():
            self._cap.release()
            logger.info(f"[VideoLoader] 已释放视频资源: {self.video_path}")


# =============================================================================
# CameraLoader — 实时摄像头流加载器
# =============================================================================

class CameraLoader(AbstractDataLoader):
    """
    从实时摄像头流按帧加载图像。

    摄像头索引从 `webcam.device` 读取。
    连接失败时最多重试 `webcam.max_retries`（默认 3）次，
    每次间隔 `webcam.retry_interval`（默认 1.0）秒。
    连接失败会抛出 RuntimeError，不静默失败。
    """

    def __init__(self, cfg: ConfigManager) -> None:
        """
        初始化 CameraLoader。

        Args:
            cfg: ConfigManager 实例，读取摄像头设备索引和分辨率配置。

        Raises:
            RuntimeError: 达到最大重试次数后仍无法连接摄像头时。
        """
        self.cfg = cfg
        # 从配置读取摄像头索引（整数设备 ID 或字符串 URL）
        self._device = cfg.get("webcam.device", default=0)
        self._max_retries: int = cfg.get("webcam.max_retries", default=3)
        self._retry_interval: float = cfg.get("webcam.retry_interval", default=1.0)

        # 分辨率（可选，None 表示使用摄像头默认值）
        resolution = cfg.get("webcam.resolution", default=None)
        self._width: int = resolution[0] if resolution and len(resolution) >= 2 else None
        self._height: int = resolution[1] if resolution and len(resolution) >= 2 else None

        self._cap: cv2.VideoCapture = self._connect()
        self._frame_id: int = 0

        logger.info(
            f"[CameraLoader] 初始化完成: device={self._device}, "
            f"分辨率={self._width}x{self._height}"
        )

    def _connect(self) -> cv2.VideoCapture:
        """带重试逻辑的摄像头连接。"""
        for attempt in range(1, self._max_retries + 1):
            cap = cv2.VideoCapture(self._device)
            if cap.isOpened():
                # 设置分辨率（如果配置了）
                if self._width and self._height:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
                logger.info(f"[CameraLoader] 摄像头连接成功 (第 {attempt} 次尝试)")
                return cap

            logger.warning(
                f"[CameraLoader] 摄像头连接失败 (第 {attempt}/{self._max_retries} 次), "
                f"device={self._device}"
            )
            if attempt < self._max_retries:
                time.sleep(self._retry_interval)

        raise RuntimeError(
            f"[CameraLoader] 达到最大重试次数 ({self._max_retries})，"
            f"无法连接摄像头 device={self._device}"
        )

    def __iter__(self) -> Iterator[dict]:
        self._frame_id = 0
        return self

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    def __next__(self) -> dict:
        if not self._cap or not self._cap.isOpened():
            raise StopIteration

        ret, frame = self._cap.read()
        if not ret:
            logger.warning("[CameraLoader] 摄像头读取失败，停止迭代")
            self.release()
            raise StopIteration

        result = {
            "frame_id":  self._frame_id,
            "source":    f"camera:{self._device}",
            "raw":       frame,
            "timestamp": time.time(),
        }
        self._frame_id += 1
        return result

    def __len__(self) -> int:
        """摄像头为无限流，返回 -1。"""
        return -1

    def release(self) -> None:
        """释放摄像头资源，必须调用。"""
        if self._cap and self._cap.isOpened():
            self._cap.release()
            logger.info("[CameraLoader] 摄像头资源已释放")
