#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
图像数据加载器 (Image Data Loader)
支持读取单张图片或整个目录（含递归扫描），
所有配置参数均从 config.yaml 中动态读取，禁止硬编码。
"""

import cv2
import time
import logging
import psutil
from pathlib import Path
from typing import List, Iterator, Optional, Union

from yolov8.core.interfaces import AbstractDataLoader

logger = logging.getLogger(__name__)


class ImageDataLoader(AbstractDataLoader):
    """
    本地图片数据加载器。

    支持：
    - 单张图片文件
    - 图片目录（可选递归扫描）

    每次迭代产出标准帧字典：
        {"frame_id": int, "source": str, "raw": np.ndarray, "timestamp": float}
    """

    def __init__(
        self,
        path: Union[str, Path],
        config=None,
        logger: Optional[logging.Logger] = None,
    ):
        """
        初始化图像加载器。

        Args:
            path: 图片文件路径或图片目录路径。
            config: ConfigManager 实例；为 None 时自动从全局获取。
            logger: 日志记录器，为 None 时使用模块级 logger。
        """
        self._logger = logger or logging.getLogger(__name__)

        # 从全局 config 读取参数
        if config is None:
            from yolov8.utils.config import get_config_manager
            config = get_config_manager()
        self._config = config

        # 读取配置
        self._extensions: List[str] = config.get(
            "data_pipeline.image.extensions",
            [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"],
        )
        self._recursive: bool = config.get("data_pipeline.image.recursive_scan", True)

        # 构建文件列表
        self._path = Path(path)
        self._file_list: List[Path] = self._build_file_list()
        self._frame_id: int = 0  # 当前帧序号（迭代状态）

        self._logger.info(
            f"ImageDataLoader 初始化完成: path={self._path}, "
            f"共 {len(self._file_list)} 张图片, 递归={self._recursive}"
        )

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _build_file_list(self) -> List[Path]:
        """扫描路径，构建图片文件列表。"""
        ext_set = {e.lower() for e in self._extensions}

        if self._path.is_file():
            if self._path.suffix.lower() in ext_set:
                return [self._path]
            else:
                self._logger.warning(
                    f"文件 {self._path} 后缀不在允许列表中，无文件可加载。"
                )
                return []

        if not self._path.is_dir():
            raise ValueError(f"路径不存在或既非文件也非目录: {self._path}")

        pattern = "**/*" if self._recursive else "*"
        files = [
            f
            for f in self._path.glob(pattern)
            if f.is_file() and f.suffix.lower() in ext_set
        ]
        files.sort()  # 稳定排序，方便调试
        return files

    # ------------------------------------------------------------------
    # AbstractDataLoader 接口实现
    # ------------------------------------------------------------------

    def __iter__(self) -> Iterator[dict]:
        """重置迭代状态并返回自身。"""
        self._frame_id = 0
        return self

    def __next__(self) -> dict:
        """读取下一张图片，返回标准帧字典。跳过损坏图片（记录 WARNING）。"""
        while self._frame_id < len(self._file_list):
            file_path = self._file_list[self._frame_id]
            self._frame_id += 1
            
            # OOM 检测
            mem_pct = psutil.virtual_memory().percent
            if mem_pct > 90.0:
                self._logger.critical(f"OOM 风险！系统内存使用率已达 {mem_pct}%")
                raise MemoryError(f"Data Pipeline 主动阻断：OOM 风险 ({mem_pct}%)")

            img = cv2.imread(str(file_path))
            if img is None:
                self._logger.warning(f"无法读取图片，已跳过: {file_path}")
                continue
                
            # 归一化处理：转为 float32 并归一化到 [0, 1]
            try:
                img_normalized = img.astype('float32') / 255.0
            except Exception as e:
                self._logger.error(f"归一化异常: {e}")
                continue

            return {
                "frame_id": self._frame_id - 1,
                "source": str(file_path),
                "raw": img_normalized,
                "timestamp": time.time(),
            }

        raise StopIteration

    def __len__(self) -> int:
        """返回图片总数（含损坏图片，迭代时会自动跳过）。"""
        return len(self._file_list)

    def release(self) -> None:
        """图片加载器无持久资源，此方法为空操作（满足接口约定）。"""
        self._logger.debug("ImageDataLoader.release() 调用（无需释放资源）。")

    # ------------------------------------------------------------------
    # 额外工具方法（稳定对外接口）
    # ------------------------------------------------------------------

    def get_file_list(self) -> List[str]:
        """返回所有待加载图片路径的字符串列表（UI 联调用）。"""
        return [str(p) for p in self._file_list]

    def reset(self) -> None:
        """手动重置迭代指针到第一张图片。"""
        self._frame_id = 0
