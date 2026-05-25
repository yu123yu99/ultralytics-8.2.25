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
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, List, Optional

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

    @classmethod
    def from_config(cls, cfg=None) -> "WatchdogConfig":
        if cfg is None:
            return cls()
        def g(key, default):
            try:
                return cfg.get(key, default=default)
            except Exception:
                return default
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

    def to_dict(self) -> dict:
        return {
            "state"         : self.state.value,
            "gpu_temp"      : self.gpu_temp,
            "cpu_temp"      : self.cpu_temp,
            "fps_limit"     : self.fps_limit,
            "model_hint"    : self.model_hint.value,
            "throttle_count": self.throttle_count,
            "last_updated"  : self.last_updated,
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

        # 防抖计数器（各方向独立）
        self._above_yellow_count = 0
        self._above_red_count    = 0
        self._above_critical_count = 0

        # pynvml 句柄（延迟初始化）
        self._nvml_handle = None
        self._nvml_ok     = False

        logger.info(
            f"[HardwareWatchdog] 初始化完成 | "
            f"黄:{self._config.temp_yellow}°C  红:{self._config.temp_red}°C  "
            f"临界:{self._config.temp_critical}°C  恢复:{self._config.temp_cool}°C"
        )

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def start(self) -> None:
        """启动后台监控线程。"""
        if self._running:
            return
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
        self._shutdown_nvml()
        logger.info("[HardwareWatchdog] 已停止")

    def get_fps_limit(self) -> float:
        """推理循环调用：获取当前允许的最大帧率。"""
        with self._lock:
            return self._status.fps_limit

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
            )

    def on_state_change(self, cb: Callable[[WatchdogStatus], None]) -> None:
        """注册热状态变更监听器（GUI 页面可用于实时显示温度告警）。"""
        self._listeners.append(cb)

    # ------------------------------------------------------------------
    # 内部：监控循环
    # ------------------------------------------------------------------

    def _watch_loop(self) -> None:
        logger.info("[HardwareWatchdog] 监控循环已进入")
        while self._running:
            try:
                gpu_temp = self._read_gpu_temp()
                self._evaluate(gpu_temp)
            except Exception as exc:
                logger.debug(f"[HardwareWatchdog] 采集异常: {exc}")

            # 响应式休眠
            t = self._config.poll_interval_sec
            step = 0.5
            elapsed = 0.0
            while elapsed < t and self._running:
                time.sleep(step)
                elapsed += step
        logger.info("[HardwareWatchdog] 监控循环已退出")

    def _evaluate(self, gpu_temp: Optional[float]) -> None:
        """根据当前温度更新热状态。"""
        with self._lock:
            old_state = self._status.state
            self._status.gpu_temp     = gpu_temp
            self._status.last_updated = time.time()

            if gpu_temp is None:
                return

            # ── 计算新状态 ────────────────────────────
            if gpu_temp >= self._config.temp_critical:
                self._above_critical_count += 1
                self._above_red_count      += 1
                self._above_yellow_count   += 1
            elif gpu_temp >= self._config.temp_red:
                self._above_critical_count = 0
                self._above_red_count     += 1
                self._above_yellow_count  += 1
            elif gpu_temp >= self._config.temp_yellow:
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
                if gpu_temp <= self._config.temp_cool:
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
            if severity[new_state] < severity[old_state] and gpu_temp > self._config.temp_cool:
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
                    fps_limit=fps,
                    model_hint=model_hint,
                    throttle_count=self._status.throttle_count,
                    last_updated=self._status.last_updated,
                )

                icon = {"normal": "✅", "yellow": "⚠️", "red": "🔴", "critical": "🚨"}.get(new_state.value, "")
                logger.warning(
                    f"[HardwareWatchdog] {icon} 热状态变更: "
                    f"{old_state.value.upper()} → {new_state.value.upper()} | "
                    f"GPU={gpu_temp:.1f}°C | FPS限速={fps} | 模型={model_hint.value}"
                )

                # 广播事件
                self._broadcast(snapshot)

    def _broadcast(self, snapshot: WatchdogStatus) -> None:
        """向监听器和 event_bus 广播状态变更。"""
        # 向 event_bus 广播
        try:
            from yolov8.utils.common.event_bus import event_bus
            event_bus.publish("THERMAL_STATE_CHANGE", snapshot.to_dict(), sender="HardwareWatchdog")
        except Exception:
            pass
        # 向注册的回调广播
        for cb in self._listeners:
            try:
                cb(snapshot)
            except Exception as exc:
                logger.debug(f"[HardwareWatchdog] 回调异常: {exc}")

    # ------------------------------------------------------------------
    # 内部：GPU 温度采集
    # ------------------------------------------------------------------

    def _read_gpu_temp(self) -> Optional[float]:
        """读取 GPU 温度（优先 pynvml，回退到 RuntimeDashboard）。"""
        # ── 方式1：pynvml 直读（最精准）──────────────────────
        if self._nvml_ok and self._nvml_handle is not None:
            try:
                import pynvml
                temp = pynvml.nvmlDeviceGetTemperature(
                    self._nvml_handle, pynvml.NVML_TEMPERATURE_GPU
                )
                return float(temp)
            except Exception:
                self._nvml_ok = False

        # ── 方式2：从 RuntimeDashboard 缓存读（避免重复采集）──
        try:
            from yolov8.utils.monitoring.runtime_dashboard import get_dashboard
            dash = get_dashboard()
            snap = dash.get_current_snapshot()
            if snap and snap.gpu_temperature is not None:
                return float(snap.gpu_temperature)
        except Exception:
            pass

        return None

    def _init_nvml(self) -> None:
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._nvml_ok     = True
            logger.info("[HardwareWatchdog] pynvml 初始化成功，直读 GPU 温度")
        except Exception as exc:
            logger.info(f"[HardwareWatchdog] pynvml 不可用（{exc}），将回退到 RuntimeDashboard")
            self._nvml_ok = False

    def _shutdown_nvml(self) -> None:
        if self._nvml_ok:
            try:
                import pynvml
                pynvml.nvmlShutdown()
            except Exception:
                pass


__all__ = ["HardwareWatchdog", "WatchdogConfig", "WatchdogStatus", "ThermalState", "ModelSizeHint"]
