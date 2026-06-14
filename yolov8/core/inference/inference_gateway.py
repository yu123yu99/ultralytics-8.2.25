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
from yolov8.utils.inference_worker import run_on_inference_worker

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
            elif config_manager is not None:
                cls._instance.update_config(config_manager)
            return cls._instance

    def __init__(self, config_manager: Any = None):
        self.config = config_manager or ConfigManager()
        self.logger = logger
        self._queue = queue.Queue()
        self._mutex = threading.Lock()
        self._device_locks: Dict[str, threading.Lock] = {}
        self._locks_mutex = threading.Lock()

        # 从配置中读取显存熔断与降级参数，绝对严禁硬编码
        self._max_gpu_mem_pct = self._float_config("prediction.max_gpu_mem_pct", 90.0)
        self._max_sys_mem_pct = self._float_config("prediction.max_sys_mem_pct", 92.0)
        self._sys_mem_yellow_pct = self._float_config("prediction.sys_mem_yellow_pct", 80.0)
        self._sys_mem_orange_pct = self._float_config("prediction.sys_mem_orange_pct", 85.0)
        self._gpu_mem_yellow_pct = self._float_config("prediction.gpu_mem_yellow_pct", 80.0)
        self._gpu_mem_orange_pct = self._float_config("prediction.gpu_mem_orange_pct", 85.0)
        self._degradation_ratio = self._float_config("prediction.degradation_ratio", 0.7)
        
        # 🔴 自愈回滞区平滑参数（全部从 config.yaml 读取，严禁硬编码）
        self._hysteresis_pct = self._float_config("prediction.hysteresis_pct", 10.0)
        self._degradation_cooldown_sec = self._float_config("prediction.degradation_cooldown_sec", 5.0)
        self._is_degraded = False
        self._below_recovery_since = 0.0

        self.logger.info(
            f"[InferenceGateway] 推理网关初始化完成。显存熔断阈值: {self._max_gpu_mem_pct}%, 系统内存熔断阈值: {self._max_sys_mem_pct}%; "
            f"黄线水位: GPU {self._gpu_mem_yellow_pct}% / Sys {self._sys_mem_yellow_pct}%; "
            f"橙线降级水位: GPU {self._gpu_mem_orange_pct}% / Sys {self._sys_mem_orange_pct}%, 降级缩放比: {self._degradation_ratio}; "
            f"回滞余量: {self._hysteresis_pct}%, 恢复冷却时长: {self._degradation_cooldown_sec}秒"
        )

    def update_config(self, config_manager: Any) -> None:
        if config_manager is self.config:
            return
        self.config = config_manager
        self._max_gpu_mem_pct = self._float_config("prediction.max_gpu_mem_pct", 90.0)
        self._max_sys_mem_pct = self._float_config("prediction.max_sys_mem_pct", 92.0)
        self._sys_mem_yellow_pct = self._float_config("prediction.sys_mem_yellow_pct", 80.0)
        self._sys_mem_orange_pct = self._float_config("prediction.sys_mem_orange_pct", 85.0)
        self._gpu_mem_yellow_pct = self._float_config("prediction.gpu_mem_yellow_pct", 80.0)
        self._gpu_mem_orange_pct = self._float_config("prediction.gpu_mem_orange_pct", 85.0)
        self._degradation_ratio = self._float_config("prediction.degradation_ratio", 0.7)
        self._hysteresis_pct = self._float_config("prediction.hysteresis_pct", 10.0)
        self._degradation_cooldown_sec = self._float_config("prediction.degradation_cooldown_sec", 5.0)
        self._is_degraded = False
        self._below_recovery_since = 0.0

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

    def _resolve_device_key(self, device: Any) -> str:
        if device == "auto" or device is None:
            try:
                import torch
                device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
        
        device_str = str(device).lower().strip()
        if device_str.isdigit():
            device_str = f"cuda:{device_str}"
        return device_str

    def _get_device_lock(self, device_key: str) -> threading.Lock:
        with self._locks_mutex:
            if device_key not in self._device_locks:
                self._device_locks[device_key] = threading.Lock()
            return self._device_locks[device_key]

    def _extract_device_index(self, device_key: str) -> int:
        if "cuda:" in device_key:
            try:
                return int(device_key.split("cuda:")[1].strip())
            except (ValueError, IndexError):
                return 0
        return 0

    def _is_cuda_device(self, device_key: str) -> bool:
        return "cuda" in str(device_key).lower()

    def check_memory_breaker(self, device_key: Optional[str] = None) -> float:
        """
        显存与系统内存熔断自保护与阶梯降级检测。

        Returns:
            degrade_ratio: 推理分辨率缩放因子（1.0 = 不降级，0.7 = 降级推理）
        """
        if device_key is None:
            device_key = self._resolve_device_key(None)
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
            if torch.cuda.is_available() and "cuda" in device_key:
                # 获取指定 GPU 的显存利用率百分比
                device_index = self._extract_device_index(device_key)
                free_mem, total_mem = torch.cuda.mem_get_info(device_index)
                used_mem = total_mem - free_mem
                gpu_mem_pct = (used_mem / total_mem) * 100.0

                if gpu_mem_pct >= self._max_gpu_mem_pct:
                    raise RuntimeError(
                        f"[GPU MELTDOWN] GPU {device_index} 显存占用率 ({gpu_mem_pct:.2f}%) 已逼近熔断红线 ({self._max_gpu_mem_pct:.2f}%)，推理网关自动熔断以防 OOM！"
                    )
        except ImportError:
            pass
        except Exception as e:
            if not isinstance(e, RuntimeError):
                self.logger.warning(f"推理网关在执行 GPU 显存监测时发生异常: {e}")
            else:
                raise

        # 3. 阶梯自愈自修复与降级策略
        
        # 3.1 黄线清理警报
        if sys_mem.percent >= self._sys_mem_yellow_pct or gpu_mem_pct >= self._gpu_mem_yellow_pct:
            self.logger.warning(
                f"[MEMORY ALERT] 触发黄线警报 (Sys: {sys_mem.percent}%, GPU: {gpu_mem_pct:.2f}%)。自动调用 CUDA 显存清理..."
            )
            try:
                import torch
                if torch.cuda.is_available() and self._is_cuda_device(device_key):
                    torch.cuda.empty_cache()
            except ImportError:
                pass

        # 3.2 基于自适应回滞区的橙线降级平滑策略 (防频闪/防抖动)
        current_max_pct = max(sys_mem.percent, gpu_mem_pct)
        # 恢复阈值 = 橙线阈值 - 回滞余量 (例如 85% - 10% = 75%)
        recovery_threshold = self._gpu_mem_orange_pct - self._hysteresis_pct

        if not self._is_degraded:
            # 当前未降级：只有超出橙线水位时，才触发降级
            if current_max_pct >= self._gpu_mem_orange_pct:
                self._is_degraded = True
                self._below_recovery_since = 0.0
                self.logger.warning(
                    f"[MEMORY DEGRADATION] 触发水位降级 (当前: {current_max_pct:.2f}%, 橙线: {self._gpu_mem_orange_pct:.2f}%)。推理尺寸缩放比例设置为: {self._degradation_ratio}"
                )
        else:
            # 当前已降级：只有水位低于恢复阈值，并且保持了足够长的时间（冷却时间），才重置为正常状态
            if current_max_pct < recovery_threshold:
                if self._below_recovery_since == 0.0:
                    self._below_recovery_since = time.time()
                
                elapsed = time.time() - self._below_recovery_since
                if elapsed >= self._degradation_cooldown_sec:
                    self._is_degraded = False
                    self.logger.info(
                        f"[MEMORY RECOVERY] 水位已持续 {elapsed:.1f} 秒低于恢复阈值 {recovery_threshold:.2f}%。退出降级状态，恢复正常分辨率推理。"
                    )
            else:
                # 水位回升，清零冷却计时器
                self._below_recovery_since = 0.0

        # 返回最终决定的降级因子
        return self._degradation_ratio if self._is_degraded else 1.0

    def _is_static_engine(self, engine: Any) -> bool:
        """
        判断推理引擎当前载入的模型是否为不支持动态维度的静态模型（例如静态 TensorRT .engine 等）。
        """
        model_path = ""
        # 1. 尝试从引擎实例中的模型属性探测
        if hasattr(engine, "model") and engine.model is not None:
            model_path = str(getattr(engine.model, "ckpt_path", "")) or str(getattr(engine.model, "pt_path", ""))
        
        # 2. 备用：从全局配置中读取
        if not model_path:
            model_path = str(self.config.get("prediction.model_path", ""))
            
        model_path_lower = model_path.lower()
        if model_path_lower.endswith(".engine") or model_path_lower.endswith(".trt"):
            return True
            
        if self.config.get("prediction.backend") == "tensorrt":
            return True
            
        return False

    def execute_predict(self, engine: Any, source: Any, **kwargs) -> Any:
        """
        通过并发网关执行安全推理，内置并发锁与队列保护
        """
        device = kwargs.get("device")
        if device is None:
            device = self.config.get("prediction.device", self.config.get("system.device", "auto"))
        device_key = self._resolve_device_key(device)

        # 执行前检测显存和内存熔断机制，获取分辨率缩放因子
        degrade_ratio = self.check_memory_breaker(device_key)
        
        # 检查模型是否为静态模型（如 TensorRT），如果是静态模型，即使触发降级，也禁止修改 imgsz
        is_static = self._is_static_engine(engine)

        # 如果触发了橙线降级，且模型不是静态的，动态缩放 kwargs 里的 imgsz
        if degrade_ratio < 1.0:
            if is_static:
                self.logger.warning("[InferenceGateway] ⚠️ 触发了内存水位橙线降级，但检测到当前加载的模型为静态硬件引擎，跳过分辨率自适应缩放以防崩溃。")
            else:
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

        # 读取自愈 OOM 重试配置
        max_retries = int(self.config.get("prediction.oom_retry.max_retries", 3))
        release_delay = float(self.config.get("prediction.oom_retry.release_delay_sec", 2.0))

        # 使用设备级别的排他互斥锁，确保并发推理在不同卡上并行，在同卡上完全隔离
        device_lock = self._get_device_lock(device_key)
        with device_lock:
            self.logger.debug(f"[InferenceGateway] 抢占推理设备独占锁 ({device_key}) 成功。输入源尺寸: {getattr(source, 'shape', 'path_or_str')}")
            
            retry_count = 0
            current_imgsz = kwargs.get("imgsz")
            if current_imgsz is None:
                current_imgsz = self.config.get("prediction.imgsz", 640)
                
            while True:
                try:
                    result = run_on_inference_worker(engine._execute_predict_original, source, **kwargs)
                    return result
                except Exception as e:
                    import torch
                    error_msg = str(e).lower()
                    is_oom = "out of memory" in error_msg or "oom" in error_msg or (torch is not None and hasattr(torch.cuda, "OutOfMemoryError") and isinstance(e, torch.cuda.OutOfMemoryError))
                    
                    if not is_oom:
                        # 其它异常，直接抛出
                        raise e
                    
                    retry_count += 1
                    if retry_count > max_retries:
                        self.logger.error(f"[InferenceGateway] ❌ 推理过程中显存溢出 (OOM)，重试已耗尽 {max_retries} 次，推理失败。")
                        raise e
                        
                    self.logger.warning(
                        f"[InferenceGateway] ⚠️ 捕获到推理显存溢出 (OOM) 异常！开始执行自愈策略 (重试 {retry_count}/{max_retries}, 延迟 {release_delay}s)..."
                    )
                    
                    # 1. 回收资源
                    if torch is not None and torch.cuda.is_available() and self._is_cuda_device(device_key):
                        torch.cuda.empty_cache()
                        
                    # 2. 如果不是静态硬件模型，才尝试降低分辨率
                    if is_static:
                        self.logger.warning("[InferenceGateway] 检测到当前模型为静态硬件引擎，仅执行显存回收，保持原尺寸重试。")
                    else:
                        degrade_ratio = self._degradation_ratio
                        if isinstance(current_imgsz, (list, tuple)):
                            current_imgsz = (max(320, int(current_imgsz[0] * degrade_ratio)), max(320, int(current_imgsz[1] * degrade_ratio)))
                        else:
                            current_imgsz = max(320, int(current_imgsz * degrade_ratio))
                            
                        kwargs["imgsz"] = current_imgsz
                        self.logger.warning(f"[InferenceGateway] OOM 降级：推理分辨率缩减为 {current_imgsz} 后尝试重试。")
                        
                    time.sleep(release_delay)
