#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/core/hardware_watchdog.py — 边缘芯片热管控与硬件看门狗

职责：
  - 持续监控 GPU/CPU 温度，对比 config.yaml 中的黄/红色警戒线
  - 温度进入黄色区 → 动态降低推理帧率至 FPS_THROTTLE_MID
  - 温度进入红色区 → 降帧至 FPS_THROTTLE_LOW，并向主循环发出切换轻量模型请求
  - 温度恢复正常区 → 自动恢复全速推理（避免频繁震荡：有回滞判断）
  - 通过 event_bus 广播状态变更，不与任何 Qt/GUI 耦合
  - 复用已有 RuntimeDashboard 的温度数据，不重复采集硬件

设计说明：
  看门狗独立运行在后台 daemon 线程，与推理线程解耦。
  推理层通过调用 HardwareWatchdog.get_fps_limit() 获取当前允许的最大帧率，
  通过 HardwareWatchdog.get_model_size_hint() 获取推荐模型规格。

使用示例::

    wd = HardwareWatchdog.instance()
    wd.start()

    # 推理循环中
    fps_limit = wd.get_fps_limit()       # 动态帧率上限
    model_hint = wd.get_model_size_hint() # "full" / "medium" / "nano"

严禁引入任何 Qt/GUI 依赖。
"""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, List, Optional

from yolov8.utils.gpu_telemetry import GpuTelemetrySnapshot, sample_gpu_telemetry

logger = logging.getLogger(__name__)

# ── 热状态枚举 ────────────────────────────────────────────────────────────────

class ThermalState(Enum):
    NORMAL    = "normal"    # 正常温区，全速运行
    YELLOW    = "yellow"    # 黄色警告，中速降帧
    RED       = "red"       # 红色危险，低速降帧 + 切换轻量模型
    CRITICAL  = "critical"  # 临界紧急，最低帧率保活


# ── 模型规格建议 ──────────────────────────────────────────────────────────────

class ModelSizeHint(Enum):
    FULL   = "full"    # 原始全精度模型
    MEDIUM = "medium"  # nano/s 级别中等模型
    NANO   = "nano"    # 最轻量 nano 模型


# ── 配置 ─────────────────────────────────────────────────────────────────────

@dataclass
class WatchdogConfig:
    """热管控配置（全部从 config.yaml 读取）。"""

    # 温度阈值（摄氏度）
    temp_yellow : float = 75.0   # 黄色警戒线
    temp_red    : float = 83.0   # 红色危险线
    temp_critical: float = 90.0   # 临界紧急线
    temp_cool   : float = 68.0   # 降温后恢复全速的温度（回滞）

    # 帧率档位（FPS）
    fps_full    : float = 30.0
    fps_mid     : float = 15.0
    fps_low     : float = 6.0
    fps_minimal : float = 2.0

    # 采样与回滞
    poll_interval_sec: float = 5.0   # 温度采样间隔
    hysteresis_count : int   = 2     # 连续 N 次高温才升级状态（防抖）
    gpu_metric_providers: tuple[str, ...] = (
        "nvml",
        "nvidia_smi",
        "torch",
        "paddle",
        "runtime_dashboard",
    )
    gpu_command_timeout_sec: float = 2.0

    @classmethod
    def from_config(cls, cfg=None) -> "WatchdogConfig":
        if cfg is None:
            try:
                from yolov8.utils.config import get_config
                cfg = get_config()
            except Exception as exc:
                logger.debug("Unable to load hardware watchdog configuration: %s", exc)

        def g(key, default):
            if cfg is None:
                return default
            try:
                val = cfg.get(key)
                if val is None:
                    if "." in key:
                        parts = key.split(".")
                        curr = cfg
                        for p in parts:
                            if hasattr(curr, "get"):
                                curr = curr.get(p)
                            elif isinstance(curr, dict):
                                curr = curr.get(p)
                            else:
                                curr = None
                                break
                        if curr is not None:
                            val = curr
                return val if val is not None else default
            except Exception:
                return default

        providers_value = g(
            "hardware_watchdog.gpu_metric_providers",
            ["nvml", "nvidia_smi", "torch", "paddle", "runtime_dashboard"],
        )
        if isinstance(providers_value, str):
            providers = tuple(
                part.strip().lower()
                for part in providers_value.split(",")
                if part.strip()
            )
        elif isinstance(providers_value, (list, tuple, set)):
            providers = tuple(
                str(part).strip().lower()
                for part in providers_value
                if str(part).strip()
            )
        else:
            providers = cls.gpu_metric_providers

        return cls(
            temp_yellow      = float(g("hardware_watchdog.temp_yellow",       75.0)),
            temp_red         = float(g("hardware_watchdog.temp_red",          83.0)),
            temp_critical    = float(g("hardware_watchdog.temp_critical",     90.0)),
            temp_cool        = float(g("hardware_watchdog.temp_cool",         68.0)),
            fps_full         = float(g("hardware_watchdog.fps_full",          30.0)),
            fps_mid          = float(g("hardware_watchdog.fps_mid",           15.0)),
            fps_low          = float(g("hardware_watchdog.fps_low",            6.0)),
            fps_minimal      = float(g("hardware_watchdog.fps_minimal",        2.0)),
            poll_interval_sec= float(g("hardware_watchdog.poll_interval_sec",  5.0)),
            hysteresis_count = int(  g("hardware_watchdog.hysteresis_count",   2)),
            gpu_metric_providers=providers or cls.gpu_metric_providers,
            gpu_command_timeout_sec=float(
                g("hardware_watchdog.gpu_command_timeout_sec", 2.0)
            ),
        )


# ── 状态快照 ─────────────────────────────────────────────────────────────────

@dataclass
class WatchdogStatus:
    state         : ThermalState  = ThermalState.NORMAL
    gpu_temp      : Optional[float] = None
    cpu_temp      : Optional[float] = None
    fps_limit     : float           = 30.0
    model_hint    : ModelSizeHint   = ModelSizeHint.FULL
    throttle_count: int             = 0   # 历史累计降级次数
    last_updated  : float           = field(default_factory=time.time)
    gpu_provider  : str             = "unavailable"
    gpu_memory_pct: Optional[float] = None
    gpu_memory_scope: str           = "unavailable"
    gpu_temperature_provider: str   = ""

    def to_dict(self) -> dict:
        return {
            "state"         : self.state.value,
            "gpu_temp"      : self.gpu_temp,
            "cpu_temp"      : self.cpu_temp,
            "fps_limit"     : self.fps_limit,
            "model_hint"    : self.model_hint.value,
            "throttle_count": self.throttle_count,
            "last_updated"  : self.last_updated,
            "gpu_provider"  : self.gpu_provider,
            "gpu_memory_pct": self.gpu_memory_pct,
            "gpu_memory_scope": self.gpu_memory_scope,
            "gpu_temperature_provider": self.gpu_temperature_provider,
        }


# ── 看门狗主体 ────────────────────────────────────────────────────────────────

class HardwareWatchdog:
    """
    边缘芯片热管控看门狗（线程安全，单例友好）。

    工作流程：
      1. 后台线程每 poll_interval_sec 秒采集一次 GPU 温度
      2. 连续 hysteresis_count 次超过阈值才升级热状态（防止单帧毛刺误触发）
      3. 热状态变更时通过 event_bus 广播 THERMAL_STATE_CHANGE 事件
      4. 推理层主动调用 get_fps_limit() / get_model_size_hint() 读取当前策略
    """

    _instance: Optional["HardwareWatchdog"] = None
    _inst_lock = threading.Lock()

    @classmethod
    def instance(cls, **kwargs) -> "HardwareWatchdog":
        with cls._inst_lock:
            if cls._instance is None:
                cls._instance = cls(**kwargs)
            return cls._instance

    @classmethod
    def get_existing_instance(cls) -> Optional["HardwareWatchdog"]:
        """Return the current singleton without creating one."""

        with cls._inst_lock:
            return cls._instance

    @classmethod
    def shutdown_instance(cls) -> None:
        """Stop and detach the singleton so a later start gets a fresh instance."""

        with cls._inst_lock:
            instance = cls._instance
            cls._instance = None
        if instance is not None:
            instance.stop()

    def __init__(self, cfg=None) -> None:
        self._cfg    = cfg
        self._config = WatchdogConfig.from_config(cfg)
        self._status = WatchdogStatus(
            fps_limit=self._config.fps_full,
            model_hint=ModelSizeHint.FULL,
        )
        self._lock     = threading.Lock()
        self._running  = False
        self._thread: Optional[threading.Thread] = None
        self._listeners: List[Callable[[WatchdogStatus], None]] = []
        self._listeners_lock = threading.Lock()
        self._events_subscribed = False

        # 防抖计数器（各方向独立）
        self._above_yellow_count = 0
        self._above_red_count    = 0
        self._above_critical_count = 0

        # pynvml 句柄列表（延迟初始化，存储 (gpu_index, handle) 元组）
        self._nvml_handles = []
        self._nvml_ok     = False
        self._last_gpu_telemetry = GpuTelemetrySnapshot()

        # 反向流控 (Backpressure) 自愈控制参数
        self._backpressure_active = False
        self._backpressure_timestamp = 0.0
        self._backpressure_cooldown_sec = 5.0

        self._subscribe_events()

        logger.info(
            f"[HardwareWatchdog] 初始化完成 | "
            f"黄:{self._config.temp_yellow}°C  红:{self._config.temp_red}°C  "
            f"临界:{self._config.temp_critical}°C  恢复:{self._config.temp_cool}°C"
        )

    def _subscribe_events(self) -> None:
        if self._events_subscribed:
            return
        try:
            from yolov8.utils.common.event_bus import event_bus
            event_bus.subscribe("CONFIG_RELOADED", self._on_config_reloaded)
            event_bus.subscribe("PROTOCOL_BACKPRESSURE", self._on_backpressure)
            self._events_subscribed = True
        except Exception as exc:
            logger.warning("Failed to subscribe hardware watchdog events: %s", exc)

    def _unsubscribe_events(self) -> None:
        if not self._events_subscribed:
            return
        try:
            from yolov8.utils.common.event_bus import event_bus

            event_bus.unsubscribe("CONFIG_RELOADED", self._on_config_reloaded)
            event_bus.unsubscribe("PROTOCOL_BACKPRESSURE", self._on_backpressure)
        except Exception:
            return
        self._events_subscribed = False

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def start(self) -> None:
        """启动后台监控线程。"""
        if self._running:
            return
        self._subscribe_events()
        self._init_nvml()
        self._running = True
        self._thread = threading.Thread(
            target=self._watch_loop,
            name="HardwareWatchdog",
            daemon=True,
        )
        self._thread.start()
        logger.info("[HardwareWatchdog] 监控线程已启动")

    def stop(self) -> None:
        """停止监控线程。"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=10)
            self._thread = None
        self._shutdown_nvml()
        self._unsubscribe_events()

        logger.info("[HardwareWatchdog] 已停止")

    def get_fps_limit(self) -> float:
        """推理循环调用：获取当前允许的最大帧率（集成了热管控与网络流控）。"""
        with self._lock:
            if self._backpressure_active:
                if time.time() - self._backpressure_timestamp > self._backpressure_cooldown_sec:
                    self._backpressure_active = False
                    logger.info("[HardwareWatchdog] OPC-UA/Modbus 反向流控警报已冷却消除，自愈恢复正常帧率上限。")
                else:
                    # 发生流控时限制为中速降帧 fps_mid 或是更低作为自愈降载
                    return min(self._status.fps_limit, self._config.fps_mid)
            return self._status.fps_limit

    def is_running(self) -> bool:
        """Return whether the monitoring loop is currently active."""

        return bool(self._running and self._thread is not None and self._thread.is_alive())

    def get_model_size_hint(self) -> str:
        """推理循环调用：获取推荐模型规格 ('full'/'medium'/'nano')。"""
        with self._lock:
            return self._status.model_hint.value

    def get_status(self) -> WatchdogStatus:
        with self._lock:
            return WatchdogStatus(
                state=self._status.state,
                gpu_temp=self._status.gpu_temp,
                cpu_temp=self._status.cpu_temp,
                fps_limit=self._status.fps_limit,
                model_hint=self._status.model_hint,
                throttle_count=self._status.throttle_count,
                last_updated=self._status.last_updated,
                gpu_provider=self._status.gpu_provider,
                gpu_memory_pct=self._status.gpu_memory_pct,
                gpu_memory_scope=self._status.gpu_memory_scope,
                gpu_temperature_provider=self._status.gpu_temperature_provider,
            )

    def on_state_change(self, cb: Callable[[WatchdogStatus], None]) -> None:
        """注册热状态变更监听器（GUI 页面可用于实时显示温度告警）。"""
        with self._listeners_lock:
            self._listeners.append(cb)

    # ------------------------------------------------------------------
    # 内部：监控循环
    # ------------------------------------------------------------------

    def _watch_loop(self) -> None:
        logger.info("[HardwareWatchdog] 监控循环已进入")
        if os.name == 'nt':
            try:
                import pythoncom
                pythoncom.CoInitialize()
                logger.info("[HardwareWatchdog] Windows 平台 COM 初始化成功")
            except Exception as exc:
                logger.warning(f"[HardwareWatchdog] 无法初始化 Windows COM 接口: {exc}")
        try:
            while self._running:
                try:
                    gpu_telemetry = self._read_gpu_telemetry()
                    self._update_gpu_telemetry_status(gpu_telemetry)
                    gpu_temp = gpu_telemetry.temperature_c
                    cpu_temp = self._read_cpu_temp()
                    self._evaluate(gpu_temp, cpu_temp)
                except Exception as exc:
                    logger.debug(f"[HardwareWatchdog] 采集异常: {exc}")

                # 响应式休眠
                t = self._config.poll_interval_sec
                step = 0.5
                elapsed = 0.0
                while elapsed < t and self._running:
                    time.sleep(step)
                    elapsed += step
        finally:
            if os.name == 'nt':
                try:
                    import pythoncom
                    pythoncom.CoUninitialize()
                    logger.info("[HardwareWatchdog] Windows 平台 COM 销毁成功")
                except Exception as exc:
                    logger.debug("Failed to uninitialize Windows COM: %s", exc)
        logger.info("[HardwareWatchdog] 监控循环已退出")

    def _evaluate(self, gpu_temp: Optional[float], cpu_temp: Optional[float]) -> None:
        """根据当前温度更新热状态。"""
        with self._lock:
            old_state = self._status.state
            self._status.gpu_temp     = gpu_temp
            self._status.cpu_temp     = cpu_temp
            self._status.last_updated = time.time()

            if gpu_temp is None and cpu_temp is None:
                return

            # 获取当前最高活动温度
            if gpu_temp is not None and cpu_temp is not None:
                active_temp = max(gpu_temp, cpu_temp)
            elif gpu_temp is not None:
                active_temp = gpu_temp
            else:
                active_temp = cpu_temp

            # ── 计算新状态 ────────────────────────────
            if active_temp >= self._config.temp_critical:
                self._above_critical_count += 1
                self._above_red_count      += 1
                self._above_yellow_count   += 1
            elif active_temp >= self._config.temp_red:
                self._above_critical_count = 0
                self._above_red_count     += 1
                self._above_yellow_count  += 1
            elif active_temp >= self._config.temp_yellow:
                self._above_critical_count = 0
                self._above_red_count      = 0
                self._above_yellow_count  += 1
            else:
                self._above_critical_count = 0
                self._above_red_count      = 0
                self._above_yellow_count   = 0

            h = self._config.hysteresis_count

            if self._above_critical_count >= h:
                new_state  = ThermalState.CRITICAL
                fps        = self._config.fps_minimal
                model_hint = ModelSizeHint.NANO
            elif self._above_red_count >= h:
                new_state  = ThermalState.RED
                fps        = self._config.fps_low
                model_hint = ModelSizeHint.NANO
            elif self._above_yellow_count >= h:
                new_state  = ThermalState.YELLOW
                fps        = self._config.fps_mid
                model_hint = ModelSizeHint.MEDIUM
            else:
                # 冷却恢复（回滞：必须降到 temp_cool 才还原）
                if active_temp <= self._config.temp_cool:
                    new_state  = ThermalState.NORMAL
                    fps        = self._config.fps_full
                    model_hint = ModelSizeHint.FULL
                else:
                    # 仍在回滞区：保持当前状态
                    new_state  = old_state
                    fps        = self._status.fps_limit
                    model_hint = self._status.model_hint

            # 防护：若新评估出来的状态严重程度低于原状态，且当前温度仍未彻底降到 temp_cool 以下，则强制锁定为原状态
            severity = {
                ThermalState.NORMAL: 0,
                ThermalState.YELLOW: 1,
                ThermalState.RED: 2,
                ThermalState.CRITICAL: 3
            }
            if severity[new_state] < severity[old_state] and active_temp > self._config.temp_cool:
                new_state  = old_state
                fps        = self._status.fps_limit
                model_hint = self._status.model_hint

            self._status.fps_limit  = fps
            self._status.model_hint = model_hint

            if new_state != old_state:
                self._status.state = new_state
                if new_state in (ThermalState.YELLOW, ThermalState.RED, ThermalState.CRITICAL):
                    self._status.throttle_count += 1

                snapshot = WatchdogStatus(
                    state=new_state,
                    gpu_temp=gpu_temp,
                    cpu_temp=cpu_temp,
                    fps_limit=fps,
                    model_hint=model_hint,
                    throttle_count=self._status.throttle_count,
                    last_updated=self._status.last_updated,
                )

                icon = {"normal": "✅", "yellow": "⚠️", "red": "🔴", "critical": "🚨"}.get(new_state.value, "")
                gpu_str = f"{gpu_temp:.1f}°C" if gpu_temp is not None else "N/A"
                cpu_str = f"{cpu_temp:.1f}°C" if cpu_temp is not None else "N/A"
                logger.warning(
                    f"[HardwareWatchdog] {icon} 热状态变更: "
                    f"{old_state.value.upper()} → {new_state.value.upper()} | "
                    f"GPU={gpu_str} | CPU={cpu_str} | FPS限速={fps} | 模型={model_hint.value}"
                )

                # 广播事件
                self._broadcast(snapshot)

    def _on_config_reloaded(self, event) -> None:
        """配置重载时的回调处理，热更新配置参数"""
        try:
            payload = getattr(event, "payload", event)
            new_config = WatchdogConfig.from_config(payload)
            with self._lock:
                self._config = new_config
                if self._status.state == ThermalState.NORMAL:
                    self._status.fps_limit = new_config.fps_full

            logger.info(
                f"[HardwareWatchdog] 监听到配置重载并热生效 | "
                f"黄:{self._config.temp_yellow}°C  红:{self._config.temp_red}°C  "
                f"临界:{self._config.temp_critical}°C  恢复:{self._config.temp_cool}°C"
            )
        except Exception as exc:
            logger.error(f"[HardwareWatchdog] 配置热更新失败: {exc}")

    def _on_backpressure(self, event) -> None:
        """监听到协议端反向流控（积压溢出），触发自愈限速"""
        with self._lock:
            self._backpressure_active = True
            self._backpressure_timestamp = time.time()
        logger.warning(
            f"[HardwareWatchdog] ⚠️ 捕获到 [{event.payload.get('protocol', 'unknown')}] 反向流控降载事件，启动自愈限速模式"
        )

    def _broadcast(self, snapshot: WatchdogStatus) -> None:
        """向监听器和 event_bus 广播状态变更。"""
        # 向 event_bus 广播
        try:
            from yolov8.utils.common.event_bus import event_bus
            event_bus.publish("THERMAL_STATE_CHANGE", snapshot.to_dict(), sender="HardwareWatchdog")
        except Exception as exc:
            logger.debug("Failed to publish thermal state change: %s", exc)
        # 向注册的回调广播
        with self._listeners_lock:
            listeners_copy = list(self._listeners)
        for cb in listeners_copy:
            try:
                cb(snapshot)
            except Exception as exc:
                logger.debug(f"[HardwareWatchdog] 回调异常: {exc}")

    # ------------------------------------------------------------------
    # 内部：GPU 温度采集
    # ------------------------------------------------------------------

    def _read_gpu_telemetry(self) -> GpuTelemetrySnapshot:
        snapshot = sample_gpu_telemetry(
            providers=self._config.gpu_metric_providers,
            nvml_handles=self._nvml_handles if self._nvml_ok else None,
            command_timeout_sec=self._config.gpu_command_timeout_sec,
            aggregate_devices=True,
        )
        self._last_gpu_telemetry = snapshot
        return snapshot

    def _update_gpu_telemetry_status(self, snapshot: GpuTelemetrySnapshot) -> None:
        with self._lock:
            self._status.gpu_provider = snapshot.provider
            self._status.gpu_memory_pct = snapshot.memory_used_pct
            self._status.gpu_memory_scope = snapshot.memory_scope
            self._status.gpu_temperature_provider = snapshot.temperature_provider

    def _read_gpu_temp(self) -> Optional[float]:
        """Read a real GPU temperature when one of the providers exposes it."""

        return self._read_gpu_telemetry().temperature_c

    def _read_cpu_temp(self) -> Optional[float]:
        """读取 CPU 温度，支持跨平台。"""
        # 1. 尝试 psutil 传感器
        try:
            import psutil
            if hasattr(psutil, "sensors_temperatures"):
                temps = psutil.sensors_temperatures()
                if temps:
                    for name in ("cpu_thermal", "cpu-thermal", "coretemp", "cpu", "soc_thermal"):
                        readings = temps.get(name)
                        if readings:
                            return float(readings[0].current)
                    for readings in temps.values():
                        if readings:
                            return float(readings[0].current)
        except Exception as exc:
            logger.debug("psutil CPU temperature probe failed: %s", exc)

        # 2. Windows 平台回退 (WMI)
        if os.name == 'nt':
            try:
                import wmi
                w = wmi.WMI(namespace="root\\wmi")
                temperature_info = w.MSAcpi_ThermalZoneTemperature()
                if temperature_info:
                    kelvin_10 = temperature_info[0].CurrentTemperature
                    return (kelvin_10 / 10.0) - 273.15
            except Exception as exc:
                logger.debug("WMI CPU temperature probe failed: %s", exc)

        # 3. Linux 平台回退 (sysfs)
        else:
            try:
                for path_str in (
                    "/sys/class/thermal/thermal_zone0/temp",
                    "/sys/class/thermal/thermal_zone1/temp",
                    "/sys/devices/virtual/thermal/thermal_zone0/temp",
                ):
                    p = Path(path_str)
                    try:
                        val = p.read_text().strip()
                        return float(val) / 1000.0
                    except FileNotFoundError:
                        continue
                    except OSError as exc:
                        logger.debug("sysfs temperature path failed: %s", exc)
            except Exception as exc:
                logger.debug("sysfs CPU temperature probe failed: %s", exc)

        return None

    def _init_nvml(self) -> None:
        if "nvml" not in self._config.gpu_metric_providers:
            self._nvml_ok = False
            self._nvml_handles = []
            return
        try:
            import pynvml
            pynvml.nvmlInit()
            device_count = pynvml.nvmlDeviceGetCount()
            self._nvml_handles = []
            for i in range(device_count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                self._nvml_handles.append((i, handle))
            self._nvml_ok     = True
            logger.info(f"[HardwareWatchdog] pynvml 初始化成功，共监控 {device_count} 张 GPU 显卡温度")
        except Exception as exc:
            fallback_names = [
                name
                for name in self._config.gpu_metric_providers
                if name != "nvml"
            ]
            logger.info(
                "[HardwareWatchdog] pynvml 不可用（%s），GPU 指标回退链: %s",
                exc,
                " -> ".join(fallback_names) or "unavailable",
            )
            self._nvml_ok = False
            self._nvml_handles = []

    def _shutdown_nvml(self) -> None:
        if self._nvml_ok:
            try:
                import pynvml
                pynvml.nvmlShutdown()
            except Exception as exc:
                logger.debug("NVML shutdown failed: %s", exc)


__all__ = ["HardwareWatchdog", "WatchdogConfig", "WatchdogStatus", "ThermalState", "ModelSizeHint"]
