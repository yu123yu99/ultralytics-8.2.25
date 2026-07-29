#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
资源管理上下文管理器
提供模型、视频等资源的自动管理和清理
"""
import torch
from pathlib import Path
from typing import Any
import logging

logger = logging.getLogger(__name__)


class ModelContext:
    """
    模型资源上下文管理器

    自动管理模型加载和卸载,确保资源正确释放

    Example:
        ```python
with ModelContext("yolov8/weights/yolov8n.pt") as model:
            results = model.predict("image.jpg")
        # 模型自动卸载,GPU内存自动释放
        ```
    """

    def __init__(self, model_path: str, device: str = "auto", verbose: bool = False):
        """
        初始化模型上下文

        Args:
            model_path: 模型文件路径
            device: 设备类型 (auto/cpu/cuda)
            verbose: 是否显示详细日志
        """
        self.model_path = model_path
        self.device = device
        self.verbose = verbose
        self.model = None
        self._initial_memory = None

    def __enter__(self):
        """进入上下文,加载模型"""
        try:
            # 记录初始GPU内存
            if torch.cuda.is_available():
                self._initial_memory = torch.cuda.memory_allocated()

            # 加载模型
            from yolov8.core.unified_yolo import load_model

            self.model = load_model(model=self.model_path, verbose=self.verbose)

            if self.verbose:
                logger.info(f"模型已加载: {self.model_path}")

            return self.model

        except Exception as e:
            logger.error(f"加载模型失败: {e}")
            raise

    def __exit__(self, exc_type, exc_val, exc_tb):
        """退出上下文,清理资源"""
        try:
            # 删除模型
            if self.model is not None:
                del self.model
                self.model = None

            # 清理GPU缓存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

                if self.verbose and self._initial_memory is not None:
                    current_memory = torch.cuda.memory_allocated()
                    freed_memory = self._initial_memory - current_memory
                    logger.info(f"GPU内存已释放: {freed_memory / 1024**2:.2f} MB")

            if self.verbose:
                logger.info("模型资源已清理")

        except Exception as e:
            logger.warning(f"清理资源时出错: {e}")

        # 不抑制异常
        return False


class VideoContext:
    """
    视频资源上下文管理器

    自动管理视频流的打开和关闭

    Example:
        ```python
        with VideoContext("video.mp4") as cap:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                # 处理帧
        # 视频流自动关闭
        ```
    """

    def __init__(self, source: Any, verbose: bool = False):
        """
        初始化视频上下文

        Args:
            source: 视频源 (文件路径/摄像头ID/RTSP流)
            verbose: 是否显示详细日志
        """
        self.source = source
        self.verbose = verbose
        self.cap = None

    def __enter__(self):
        """进入上下文,打开视频流"""
        try:
            import cv2

            self.cap = cv2.VideoCapture(self.source)

            if not self.cap.isOpened():
                raise RuntimeError(f"无法打开视频源: {self.source}")

            if self.verbose:
                fps = self.cap.get(cv2.CAP_PROP_FPS)
                width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                logger.info(f"视频已打开: {width}x{height} @ {fps}fps")

            return self.cap

        except Exception as e:
            logger.error(f"打开视频失败: {e}")
            raise

    def __exit__(self, exc_type, exc_val, exc_tb):
        """退出上下文,关闭视频流"""
        try:
            if self.cap is not None:
                self.cap.release()
                self.cap = None

            if self.verbose:
                logger.info("视频流已关闭")

        except Exception as e:
            logger.warning(f"关闭视频流时出错: {e}")

        return False


class FileContext:
    """
    文件资源上下文管理器(增强版)

    提供原子写入和自动备份功能

    Example:
        ```python
        with FileContext("config.yaml", mode='w', backup=True) as f:
            f.write(content)
        # 文件自动关闭,失败时自动恢复备份
        ```
    """

    def __init__(
        self, file_path: str, mode: str = "r", encoding: str = "utf-8", backup: bool = False, atomic: bool = True
    ):
        """
        初始化文件上下文

        Args:
            file_path: 文件路径
            mode: 打开模式
            encoding: 编码
            backup: 是否创建备份
            atomic: 是否使用原子写入
        """
        self.file_path = Path(file_path)
        self.mode = mode
        self.encoding = encoding
        self.backup = backup
        self.atomic = atomic and "w" in mode

        self.file = None
        self.temp_path = None
        self.backup_path = None

    def __enter__(self):
        """进入上下文,打开文件"""
        try:
            # 创建备份
            if self.backup and self.file_path.exists():
                self.backup_path = self.file_path.with_suffix(".bak")
                import shutil

                shutil.copy2(self.file_path, self.backup_path)

            # 原子写入:先写临时文件
            if self.atomic:
                self.temp_path = self.file_path.with_suffix(".tmp")
                self.file = open(self.temp_path, self.mode, encoding=self.encoding)
            else:
                self.file = open(self.file_path, self.mode, encoding=self.encoding)

            return self.file

        except Exception as e:
            logger.error(f"打开文件失败: {e}")
            raise

    def __exit__(self, exc_type, exc_val, exc_tb):
        """退出上下文,关闭文件"""
        try:
            # 关闭文件
            if self.file is not None:
                self.file.close()
                self.file = None

            # 原子写入:重命名临时文件
            if self.atomic and self.temp_path:
                if exc_type is None:
                    # 成功:重命名临时文件
                    self.temp_path.replace(self.file_path)
                else:
                    # 失败:删除临时文件,恢复备份
                    if self.temp_path.exists():
                        self.temp_path.unlink()
                    if self.backup_path and self.backup_path.exists():
                        import shutil

                        shutil.copy2(self.backup_path, self.file_path)

        except Exception as e:
            logger.warning(f"关闭文件时出错: {e}")

        return False


class MemoryOrchestrator:
    """
    全局显存与内存编排器
    专门负责跨模块的资源协调，防止多模型并存导致的 OOM
    """
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(MemoryOrchestrator, cls).__new__(cls)
        return cls._instance

    @staticmethod
    def force_collect():
        """执行资源回收，避免在后台线程析构主线程拥有的对象。"""
        import gc
        import threading
        import torch

        # PySide 等扩展对象可能带有主线程亲和性。后台显式 GC 会在调用线程
        # 执行包装器析构，因此仅允许主线程触发全局 Python 对象回收。
        python_gc_collected = threading.current_thread() is threading.main_thread()
        if python_gc_collected:
            gc.collect()
        else:
            logger.debug("[MemoryOrchestrator] 后台线程跳过 Python 全局 GC")

        # 2. 清理 PyTorch 显存缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            # 🔴 增强：清理 cuBLAS 工作区
            torch.cuda.synchronize()

        cleanup_scope = "Python GC + CUDA" if python_gc_collected else "CUDA"
        logger.info("[MemoryOrchestrator] 已执行资源强制回收(%s)", cleanup_scope)

    def prepare_for_heavy_model(self, required_gb: float = 4.0):
        """
        为加载重型模型（如 VLM）做准备。
        🔴 增强：增加显存碎片率预测与自愈逻辑
        """
        import torch
        if not torch.cuda.is_available():
            return
            
        free_mem, total_mem = torch.cuda.mem_get_info()
        free_gb = free_mem / (1024**3)
        total_gb = total_mem / (1024**3)
        
        # 碎片率检查 (如果已分配内存很大但剩余可用连续显存很小)
        allocated = torch.cuda.memory_allocated() / (1024**3)
        reserved = torch.cuda.memory_reserved() / (1024**3)
        fragmentation = (reserved - allocated) / reserved if reserved > 0 else 0
        
        if free_gb < required_gb or fragmentation > 0.3:
            logger.warning(
                f"[MemoryOrchestrator] 显存资源受限 (Free: {free_gb:.1f}/{total_gb:.1f}GB, "
                f"Frag: {fragmentation:.1%})，"
                f"启动系统自愈清理..."
            )
            self.force_collect()

    def start_periodic_cleanup(self, interval_seconds: int = 300):
        """
        启动后台定时清理，针对 7x24 小时运行优化。
        """
        import threading
        import time
        
        def _cleanup_loop():
            while True:
                time.sleep(interval_seconds)
                logger.debug("[MemoryOrchestrator] 执行例行资源回收...")
                self.force_collect()
        
        t = threading.Thread(target=_cleanup_loop, daemon=True, name="MemoryCleanupThread")
        t.start()
        logger.info(f"[MemoryOrchestrator] 定时清理任务已启动，间隔: {interval_seconds}s")

# 便捷函数
def with_model(model_path: str, device: str = "auto", verbose: bool = False):
    """
    模型上下文管理器装饰器
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            orchestrator = MemoryOrchestrator()
            orchestrator.prepare_for_heavy_model()
            with ModelContext(model_path, device, verbose) as model:
                return func(model, *args, **kwargs)
        return wrapper
    return decorator


__all__ = ["ModelContext", "VideoContext", "FileContext", "with_model", "MemoryOrchestrator"]
