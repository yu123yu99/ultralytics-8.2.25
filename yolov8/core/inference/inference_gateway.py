# -*- coding: utf-8 -*-
"""
yolov8/core/inference/inference_gateway.py — 推理并发网关
提供多路推理请求队列管理、并发排他锁、以及显存熔断保护
"""
import time
import logging
import queue
import threading
from typing import Any, Dict, Optional

from yolov8.core.inference.memory_pressure import (
    MemoryPressureController,
    MemoryPressureDecision,
    MemoryPressurePolicy,
)
from yolov8.utils.config import ConfigManager
from yolov8.utils.gpu_telemetry import (
    GpuTelemetrySnapshot,
    clear_gpu_cache,
    sample_gpu_telemetry,
)
from yolov8.utils.device_resolution import canonicalize_runtime_device_key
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

    @classmethod
    def get_existing_instance(cls) -> Optional["InferenceGateway"]:
        """Return the current singleton without creating one."""

        with cls._lock:
            return cls._instance

    def __init__(self, config_manager: Any = None):
        self.config = config_manager or ConfigManager()
        self.logger = logger
        self._queue = queue.Queue()
        self._mutex = threading.Lock()
        self._device_locks: Dict[str, threading.Lock] = {}
        self._locks_mutex = threading.Lock()

        # 从配置中读取显存熔断与降级参数
        self._load_memory_config()
        self._pressure_controller = MemoryPressureController(self._memory_policy())
        self._last_sys_mem_pct = 0.0
        self._last_gpu_mem_pct: float | None = None
        self._last_memory_sample_at = 0.0
        self._gpu_metric_provider = "unavailable"
        self._gpu_memory_scope = "unavailable"
        self._degradation_log_lock = threading.Lock()
        self._last_degradation_shape: tuple[Any, Any] | None = None
        self._static_degradation_logged = False
        self._breaker_event_lock = threading.Lock()
        self._breaker_event_episode_id = ""

        self.logger.info(
            f"[InferenceGateway] 推理网关初始化完成。显存熔断阈值: {self._max_gpu_mem_pct}%, 系统内存熔断阈值: {self._max_sys_mem_pct}%; "
            f"黄线水位: GPU {self._gpu_mem_yellow_pct}% / Sys {self._sys_mem_yellow_pct}%; "
            f"橙线降级水位: GPU {self._gpu_mem_orange_pct}% / Sys {self._sys_mem_orange_pct}%, 降级缩放比: {self._degradation_ratio}; "
            f"回滞余量: {self._hysteresis_pct}%, 恢复冷却时长: {self._degradation_cooldown_sec}秒"
        )

    def _load_memory_config(self) -> None:
        self._max_gpu_mem_pct = self._float_config("prediction.max_gpu_mem_pct", 90.0)
        self._max_sys_mem_pct = self._float_config("prediction.max_sys_mem_pct", 92.0)
        self._sys_mem_yellow_pct = self._float_config("prediction.sys_mem_yellow_pct", 80.0)
        self._sys_mem_orange_pct = self._float_config("prediction.sys_mem_orange_pct", 85.0)
        self._gpu_mem_yellow_pct = self._float_config("prediction.gpu_mem_yellow_pct", 80.0)
        self._gpu_mem_orange_pct = self._float_config("prediction.gpu_mem_orange_pct", 85.0)
        self._degradation_ratio = self._float_config("prediction.degradation_ratio", 0.7)
        self._hysteresis_pct = self._float_config("prediction.hysteresis_pct", 10.0)
        self._degradation_cooldown_sec = self._float_config("prediction.degradation_cooldown_sec", 5.0)
        self._memory_alert_log_cooldown_sec = self._float_config(
            "prediction.memory_alert_log_cooldown_sec", 30.0
        )
        self._memory_cleanup_cooldown_sec = self._float_config(
            "prediction.memory_cleanup_cooldown_sec", 60.0
        )
        self._memory_alert_recovery_cooldown_sec = self._float_config(
            "prediction.memory_alert_recovery_cooldown_sec", 5.0
        )
        self._memory_cleanup_enabled = self._bool_config(
            "prediction.memory_cleanup_enabled", True
        )
        self._gpu_metric_providers = self._sequence_config(
            "prediction.gpu_metric_providers",
            ("torch", "paddle", "runtime_dashboard"),
        )

    def _memory_policy(self) -> MemoryPressurePolicy:
        return MemoryPressurePolicy(
            sys_yellow_pct=self._sys_mem_yellow_pct,
            sys_orange_pct=self._sys_mem_orange_pct,
            gpu_yellow_pct=self._gpu_mem_yellow_pct,
            gpu_orange_pct=self._gpu_mem_orange_pct,
            hysteresis_pct=self._hysteresis_pct,
            alert_log_cooldown_sec=self._memory_alert_log_cooldown_sec,
            cleanup_cooldown_sec=self._memory_cleanup_cooldown_sec,
            alert_recovery_cooldown_sec=self._memory_alert_recovery_cooldown_sec,
            degradation_cooldown_sec=self._degradation_cooldown_sec,
        )

    def update_config(self, config_manager: Any) -> None:
        if config_manager is self.config:
            return
        self.config = config_manager
        self._load_memory_config()
        self._pressure_controller.update_policy(self._memory_policy())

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

    def _bool_config(self, key: str, default: bool) -> bool:
        try:
            value = self.config.get(key, default)
        except Exception:
            return bool(default)
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"true", "1", "yes", "on"}:
                return True
            if normalized in {"false", "0", "no", "off"}:
                return False
        return bool(default)

    def _sequence_config(self, key: str, default: tuple[str, ...]) -> tuple[str, ...]:
        try:
            value = self.config.get(key, default)
        except Exception:
            return default
        if isinstance(value, str):
            values = value.split(",")
        elif isinstance(value, (list, tuple)):
            values = value
        else:
            return default
        normalized = tuple(str(item).strip().lower() for item in values if str(item).strip())
        return normalized or default

    def _resolve_device_key(self, device: Any) -> str:
        return canonicalize_runtime_device_key(device)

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

        import psutil
        sys_memory_pct = float(psutil.virtual_memory().percent)
        gpu_snapshot = self._sample_gpu_memory(device_key)
        gpu_memory_pct = gpu_snapshot.memory_used_pct
        now = time.monotonic()

        self._last_sys_mem_pct = sys_memory_pct
        self._last_gpu_mem_pct = gpu_memory_pct
        self._last_memory_sample_at = time.time()
        self._gpu_metric_provider = gpu_snapshot.provider
        self._gpu_memory_scope = gpu_snapshot.memory_scope

        # 保持现有运行时阈值调节用法兼容，配置热更新也由同一策略入口生效。
        self._pressure_controller.update_policy(self._memory_policy())
        decision = self._pressure_controller.evaluate(
            sys_memory_pct=sys_memory_pct,
            gpu_memory_pct=gpu_memory_pct,
            now=now,
        )
        self._apply_memory_decision(decision, gpu_snapshot, now)

        if sys_memory_pct >= self._max_sys_mem_pct:
            self._publish_breaker_event_once(decision)
            raise RuntimeError(
                f"[SYSTEM MELTDOWN] 系统内存使用率 ({sys_memory_pct:.2f}%) 已达到熔断红线 "
                f"({self._max_sys_mem_pct:.2f}%)，推理网关自动熔断"
            )
        if gpu_memory_pct is not None and gpu_memory_pct >= self._max_gpu_mem_pct:
            self._publish_breaker_event_once(decision)
            raise RuntimeError(
                f"[GPU MELTDOWN] GPU {gpu_snapshot.device_index} 显存占用率 "
                f"({gpu_memory_pct:.2f}%) 已达到熔断红线 ({self._max_gpu_mem_pct:.2f}%)，"
                f"推理网关自动熔断以防 OOM；provider={gpu_snapshot.provider}, "
                f"scope={gpu_snapshot.memory_scope}"
            )
        return self._degradation_ratio if decision.degraded else 1.0

    def _sample_gpu_memory(self, device_key: str) -> GpuTelemetrySnapshot:
        if not self._is_cuda_device(device_key):
            return GpuTelemetrySnapshot(device_index=0)
        return sample_gpu_telemetry(
            self._extract_device_index(device_key),
            providers=self._gpu_metric_providers,
        )

    def _apply_memory_decision(
        self,
        decision: MemoryPressureDecision,
        gpu_snapshot: GpuTelemetrySnapshot,
        now: float,
    ) -> None:
        gpu_text = (
            f"{self._last_gpu_mem_pct:.2f}%"
            if self._last_gpu_mem_pct is not None
            else "不可用"
        )
        if decision.should_log_alert:
            self.logger.warning(
                f"[MEMORY ALERT][{decision.episode_id}] 内存压力持续存在 "
                f"(Sys={self._last_sys_mem_pct:.2f}%, GPU={gpu_text}, "
                f"provider={gpu_snapshot.provider}, scope={gpu_snapshot.memory_scope})"
            )

        cleanup_succeeded = False
        if (
            decision.should_cleanup_gpu
            and self._memory_cleanup_enabled
            and gpu_snapshot.available
            and self._pressure_controller.claim_cleanup(now)
        ):
            cleanup_succeeded = clear_gpu_cache(gpu_snapshot.provider)
            self._pressure_controller.record_cleanup_result(succeeded=cleanup_succeeded)
            if cleanup_succeeded:
                self.logger.info(
                    f"[MEMORY CLEANUP][{decision.episode_id}] 已清理 "
                    f"{gpu_snapshot.provider} GPU 缓存"
                )

        if decision.alert_started:
            self._publish_memory_event("pressure_started", decision, cleanup_succeeded)
        elif decision.alert_recovered:
            self.logger.info(
                f"[MEMORY RECOVERY][{decision.episode_id}] 系统与 GPU 指标持续低于黄线恢复阈值"
            )
            self._publish_memory_event("pressure_recovered", decision)

        if decision.degradation_started:
            self._reset_degradation_log_state()
            self.logger.warning(
                f"[MEMORY DEGRADATION][{decision.episode_id}] 触发橙线降级 "
                f"(Sys={self._last_sys_mem_pct:.2f}%, GPU={gpu_text})，"
                f"推理尺寸缩放比例={self._degradation_ratio}"
            )
            self._publish_memory_event("degradation_started", decision)
        elif decision.degradation_recovered:
            self._reset_degradation_log_state()
            self.logger.info(
                f"[MEMORY RECOVERY][{decision.episode_id}] 内存水位稳定，恢复正常分辨率推理"
            )
            self._publish_memory_event("degradation_recovered", decision)

    def _reset_degradation_log_state(self) -> None:
        with self._degradation_log_lock:
            self._last_degradation_shape = None
            self._static_degradation_logged = False

    def _publish_breaker_event_once(self, decision: MemoryPressureDecision) -> None:
        with self._breaker_event_lock:
            if self._breaker_event_episode_id == decision.episode_id:
                return
            self._breaker_event_episode_id = decision.episode_id
        self._publish_memory_event("breaker_tripped", decision)

    def _publish_memory_event(
        self,
        status: str,
        decision: MemoryPressureDecision,
        cleanup_succeeded: bool = False,
    ) -> None:
        try:
            from yolov8.utils.common.event_bus import event_bus

            event_bus.publish(
                "INFERENCE_MEMORY_PRESSURE",
                {
                    "status": status,
                    "episode_id": decision.episode_id,
                    "system_memory_pct": self._last_sys_mem_pct,
                    "gpu_memory_pct": self._last_gpu_mem_pct,
                    "gpu_provider": self._gpu_metric_provider,
                    "gpu_memory_scope": self._gpu_memory_scope,
                    "degraded": decision.degraded,
                    "cleanup_succeeded": cleanup_succeeded,
                },
                sender="InferenceGateway",
            )
        except Exception as exc:
            self.logger.debug("发布推理内存压力事件失败: %s", exc)

    def get_memory_pressure_status(self) -> Dict[str, Any]:
        """Return the latest queryable memory-pressure state."""

        status = self._pressure_controller.snapshot()
        status.update(
            {
                "system_memory_pct": self._last_sys_mem_pct,
                "gpu_memory_pct": self._last_gpu_mem_pct,
                "gpu_provider": self._gpu_metric_provider,
                "gpu_memory_scope": self._gpu_memory_scope,
                "last_sampled_at": self._last_memory_sample_at,
            }
        )
        return status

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
            from yolov8.utils.inference_config import build_inference_params

            device = build_inference_params(self.config)["device"]
        device_key = self._resolve_device_key(device)

        # 执行前检测显存和内存熔断机制，获取分辨率缩放因子
        degrade_ratio = self.check_memory_breaker(device_key)
        
        # 检查模型是否为静态模型（如 TensorRT），如果是静态模型，即使触发降级，也禁止修改 imgsz
        is_static = self._is_static_engine(engine)

        # 如果触发了橙线降级，且模型不是静态的，动态缩放 kwargs 里的 imgsz
        if degrade_ratio < 1.0:
            if is_static:
                with self._degradation_log_lock:
                    if not self._static_degradation_logged:
                        self.logger.warning(
                            "[InferenceGateway] 触发内存橙线降级，但当前模型为静态硬件引擎，"
                            "跳过分辨率自适应缩放"
                        )
                        self._static_degradation_logged = True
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
                shape_change = (orig_imgsz, new_imgsz)
                with self._degradation_log_lock:
                    if new_imgsz != orig_imgsz and shape_change != self._last_degradation_shape:
                        self.logger.warning(
                            f"[InferenceGateway] 内存降级：YOLO 推理尺寸从 {orig_imgsz} "
                            f"动态缩减为 {new_imgsz}"
                        )
                        self._last_degradation_shape = shape_change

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
                    worker_key = getattr(engine, "_model_worker_key", None)
                    if worker_key:
                        result = run_on_inference_worker(
                            engine._execute_predict_original,
                            source,
                            worker_key=worker_key,
                            **kwargs,
                        )
                    else:
                        result = run_on_inference_worker(
                            engine._execute_predict_original,
                            source,
                            **kwargs,
                        )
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
