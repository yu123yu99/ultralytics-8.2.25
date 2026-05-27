# -*- coding: utf-8 -*-
"""
yolov8/core/inference/inference_gateway.py — 推理并发网关
提供多路推理请求队列管理、并发排他锁、以及显存熔断保护
"""
import time
import logging
import queue
import threading
from typing import Any, Dict, List, Optional, Union
import numpy as np

from yolov8.core.inference.result_schema import DetectionResult
from yolov8.utils.config import ConfigManager

logger = logging.getLogger(__name__)

class InferenceGateway:
    """
    推理并发网关 (单例模式)
    """
    _instance: Optional["InferenceGateway"] = None
    _lock = threading.Lock()

    @classmethod
    def instance(cls, config_manager: Any = None) -> "InferenceGateway":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(config_manager)
            return cls._instance

    def __init__(self, config_manager: Any = None):
        self.config = config_manager or ConfigManager()
        self.logger = logger
        self._queue = queue.Queue()
        self._mutex = threading.Lock()

        # 从配置中读取显存熔断与降级参数，绝对严禁硬编码
        self._max_gpu_mem_pct = self._float_config("prediction.max_gpu_mem_pct", 90.0)
        self._max_sys_mem_pct = self._float_config("prediction.max_sys_mem_pct", 92.0)
        self._sys_mem_yellow_pct = self._float_config("prediction.sys_mem_yellow_pct", 80.0)
        self._sys_mem_orange_pct = self._float_config("prediction.sys_mem_orange_pct", 85.0)
        self._gpu_mem_yellow_pct = self._float_config("prediction.gpu_mem_yellow_pct", 80.0)
        self._gpu_mem_orange_pct = self._float_config("prediction.gpu_mem_orange_pct", 85.0)
        self._degradation_ratio = self._float_config("prediction.degradation_ratio", 0.7)
        self.logger.info(
            f"[InferenceGateway] 推理网关初始化完成。显存熔断阈值: {self._max_gpu_mem_pct}%, 系统内存熔断阈值: {self._max_sys_mem_pct}%; "
            f"黄线水位: GPU {self._gpu_mem_yellow_pct}% / Sys {self._sys_mem_yellow_pct}%; "
            f"橙线降级水位: GPU {self._gpu_mem_orange_pct}% / Sys {self._sys_mem_orange_pct}%, 降级缩放比: {self._degradation_ratio}"
        )

    def _float_config(self, key: str, default: float) -> float:
        try:
            value = self.config.get(key, default)
        except Exception:
            return float(default)
        if not isinstance(value, (int, float, str)):
            return float(default)
        try:
            return float(value)
        except (TypeError, ValueError):
            return float(default)

    def check_memory_breaker(self) -> float:
        """
        显存与系统内存熔断自保护与阶梯降级检测。

        Returns:
            degrade_ratio: 推理分辨率缩放因子（1.0 = 不降级，0.7 = 降级推理）
        """
        # 1. 系统内存检测
        import psutil
        sys_mem = psutil.virtual_memory()
        if sys_mem.percent >= self._max_sys_mem_pct:
            raise RuntimeError(
                f"[SYSTEM MELTDOWN] 系统内存使用率 ({sys_mem.percent}%) 已逼近熔断红线 ({self._max_sys_mem_pct}%)，推理网关自动熔断！"
            )

        # 2. GPU 显存检测
        gpu_mem_pct = 0.0
        try:
            import torch
            if torch.cuda.is_available():
                # 获取当前 GPU 的显存利用率百分比
                device_id = torch.cuda.current_device()
                free_mem, total_mem = torch.cuda.mem_get_info(device_id)
                used_mem = total_mem - free_mem
                gpu_mem_pct = (used_mem / total_mem) * 100.0

                if gpu_mem_pct >= self._max_gpu_mem_pct:
                    raise RuntimeError(
                        f"[GPU MELTDOWN] GPU 显存占用率 ({gpu_mem_pct:.2f}%) 已逼近熔断红线 ({self._max_gpu_mem_pct:.2f}%)，推理网关自动熔断以防 OOM！"
                    )
        except ImportError:
            pass
        except Exception as e:
            if not isinstance(e, RuntimeError):
                self.logger.warning(f"推理网关在执行 GPU 显存监测时发生异常: {e}")
            else:
                raise

        # 3. 阶梯自愈降级策略
        degrade_ratio = 1.0

        # 3.1 黄线清理警告
        if sys_mem.percent >= self._sys_mem_yellow_pct or gpu_mem_pct >= self._gpu_mem_yellow_pct:
            self.logger.warning(
                f"[MEMORY ALERT] 触发黄线警报 (Sys: {sys_mem.percent}%, GPU: {gpu_mem_pct:.2f}%)。自动调用 CUDA 显存清理..."
            )
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

        # 3.2 橙线降级策略
        if sys_mem.percent >= self._sys_mem_orange_pct or gpu_mem_pct >= self._gpu_mem_orange_pct:
            degrade_ratio = self._degradation_ratio
            self.logger.warning(
                f"[MEMORY DEGRADATION] 触发橙线降级 (Sys: {sys_mem.percent}%, GPU: {gpu_mem_pct:.2f}%)。推理尺寸缩放比例设置为: {degrade_ratio}"
            )

        return degrade_ratio

    def execute_predict(self, engine: Any, source: Any, **kwargs) -> Any:
        """
        通过并发网关执行安全推理，内置并发锁与队列保护
        """
        # 执行前检测显存和内存熔断机制，获取分辨率缩放因子
        degrade_ratio = self.check_memory_breaker()

        # 如果触发了橙线降级，动态缩放 kwargs 里的 imgsz
        if degrade_ratio < 1.0:
            orig_imgsz = kwargs.get("imgsz")
            if orig_imgsz is None:
                orig_imgsz = self.config.get("prediction.imgsz", 640)

            # 如果原尺寸是 tuple/list，分别缩放
            if isinstance(orig_imgsz, (list, tuple)):
                new_imgsz = (max(320, int(orig_imgsz[0] * degrade_ratio)), max(320, int(orig_imgsz[1] * degrade_ratio)))
            else:
                new_imgsz = max(320, int(orig_imgsz * degrade_ratio))

            kwargs["imgsz"] = new_imgsz
            self.logger.warning(f"[InferenceGateway] 显存降级：YOLO 推理尺寸从 {orig_imgsz} 动态缩减为 {new_imgsz}")

        # 使用网关级别排他互斥锁，确保并发推理流水线完全隔离，防止多路 RTSP 流多线程预测引起的 CUDA 冲突
        with self._mutex:
            self.logger.debug(f"[InferenceGateway] 抢占推理独占锁成功。输入源尺寸: {getattr(source, 'shape', 'path_or_str')}")
            # 调用底层引擎进行真实的 YOLO 推理
            result = engine._execute_predict_original(source, **kwargs)
            return result
