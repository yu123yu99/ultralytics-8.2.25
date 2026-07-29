"""Shared runtime resource telemetry for GUI and governance reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
import time
from typing import Any


logger = logging.getLogger(__name__)


def config_value(config: Any, key: str, default: Any) -> Any:
    if config is None:
        try:
            from yolov8.utils.common.env_config import get_config_manager

            config = get_config_manager()
        except Exception:
            logger.debug("Unable to initialize the configuration manager", exc_info=True)
            return default
    try:
        value = config.get(key, default)
    except TypeError:
        try:
            value = config.get(key)
        except Exception:
            logger.debug("Unable to read runtime setting %s", key, exc_info=True)
            return default
    except Exception:
        logger.debug("Unable to read runtime setting %s", key, exc_info=True)
        return default
    return default if value is None else value


def config_float(config: Any, key: str, default: float) -> float:
    try:
        return float(config_value(config, key, default))
    except (TypeError, ValueError):
        return float(default)


def config_int(config: Any, key: str, default: int) -> int:
    try:
        return int(config_value(config, key, default))
    except (TypeError, ValueError):
        return int(default)


def config_sequence(config: Any, key: str, default: tuple[str, ...]) -> tuple[str, ...]:
    value = config_value(config, key, default)
    if isinstance(value, str):
        values = value.split(",")
    elif isinstance(value, (list, tuple, set)):
        values = value
    else:
        return default
    normalized = tuple(str(item).strip().lower() for item in values if str(item).strip())
    return normalized or default


@dataclass(frozen=True, slots=True)
class RuntimeGuardThresholds:
    memory_warning_mb: float
    cpu_warning_pct: float
    fps_warning_threshold: float
    active_timer_warning_count: int
    running_qthread_warning_count: int
    tray_warning_count: int
    gpu_memory_warning_pct: float

    @classmethod
    def from_config(cls, config: Any = None) -> "RuntimeGuardThresholds":
        return cls(
            memory_warning_mb=config_float(config, "runtime_guard.memory_warning_mb", 4096.0),
            cpu_warning_pct=config_float(config, "runtime_guard.cpu_warning_pct", 90.0),
            fps_warning_threshold=config_float(
                config, "runtime_guard.fps_warning_threshold", 5.0
            ),
            active_timer_warning_count=config_int(
                config, "runtime_guard.active_timer_warning_count", 40
            ),
            running_qthread_warning_count=config_int(
                config, "runtime_guard.running_qthread_warning_count", 8
            ),
            tray_warning_count=config_int(config, "runtime_guard.tray_warning_count", 1),
            gpu_memory_warning_pct=config_float(
                config, "runtime_guard.gpu_memory_warning_pct", 85.0
            ),
        )


@dataclass(frozen=True, slots=True)
class RuntimeResourceSnapshot:
    gpu_available: bool = False
    gpu_provider: str = "unavailable"
    gpu_memory_pct: float | None = None
    gpu_memory_scope: str = "unavailable"
    gpu_temperature_c: float | None = None
    gpu_temperature_provider: str = ""
    thermal_state: str = "unavailable"
    hardware_watchdog_running: bool = False
    inference_gateway_available: bool = False
    inference_memory_alert_active: bool = False
    inference_degraded: bool = False
    inference_pressure_episode_id: str = ""
    inference_cleanup_count: int = 0
    inference_cleanup_attempt_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def collect_runtime_resource_snapshot(config: Any = None) -> RuntimeResourceSnapshot:
    state = RuntimeResourceSnapshot().to_dict()
    stale_after_sec = max(
        config_float(
            config,
            "runtime_guard.telemetry_stale_after_sec",
            15.0,
        ),
        0.0,
    )
    sampled_now = time.time()

    try:
        from yolov8.apps.hardware_watchdog import HardwareWatchdog

        watchdog = HardwareWatchdog.get_existing_instance()
        if watchdog is not None:
            status = watchdog.get_status()
            watchdog_running = watchdog.is_running()
            state["hardware_watchdog_running"] = watchdog_running
            status_age = sampled_now - float(getattr(status, "last_updated", 0.0) or 0.0)
            if watchdog_running and status_age <= stale_after_sec:
                state.update({
                    "gpu_provider": status.gpu_provider,
                    "gpu_memory_pct": status.gpu_memory_pct,
                    "gpu_memory_scope": status.gpu_memory_scope,
                    "gpu_temperature_c": status.gpu_temp,
                    "gpu_temperature_provider": status.gpu_temperature_provider,
                    "thermal_state": status.state.value,
                })
    except Exception:
        logger.debug("Hardware watchdog telemetry is unavailable", exc_info=True)

    try:
        from yolov8.core.inference.inference_gateway import InferenceGateway

        gateway = InferenceGateway.get_existing_instance()
        if gateway is not None:
            pressure = gateway.get_memory_pressure_status()
            state["inference_gateway_available"] = True
            pressure_age = sampled_now - float(pressure.get("last_sampled_at") or 0.0)
            if pressure_age <= stale_after_sec:
                state.update({
                    "inference_memory_alert_active": bool(pressure.get("alert_active")),
                    "inference_degraded": bool(pressure.get("degraded")),
                    "inference_pressure_episode_id": str(pressure.get("episode_id") or ""),
                    "inference_cleanup_count": int(pressure.get("cleanup_count") or 0),
                    "inference_cleanup_attempt_count": int(
                        pressure.get("cleanup_attempt_count") or 0
                    ),
                })
                if state["gpu_memory_pct"] is None and pressure.get("gpu_memory_pct") is not None:
                    state["gpu_provider"] = str(
                        pressure.get("gpu_provider") or "unavailable"
                    )
                    state["gpu_memory_pct"] = float(pressure["gpu_memory_pct"])
                    state["gpu_memory_scope"] = str(
                        pressure.get("gpu_memory_scope") or "unavailable"
                    )
    except Exception:
        logger.debug("Inference gateway pressure telemetry is unavailable", exc_info=True)

    if state["gpu_provider"] == "unavailable" or state["gpu_memory_pct"] is None:
        try:
            from yolov8.utils.gpu_telemetry import sample_gpu_telemetry

            providers = config_sequence(
                config,
                "hardware_watchdog.gpu_metric_providers",
                ("nvml", "nvidia_smi", "torch", "paddle", "runtime_dashboard"),
            )
            snapshot = sample_gpu_telemetry(
                providers=providers,
                command_timeout_sec=config_float(
                    config, "hardware_watchdog.gpu_command_timeout_sec", 2.0
                ),
                aggregate_devices=True,
            )
            if snapshot.available:
                state.update(
                    {
                        "gpu_provider": snapshot.provider,
                        "gpu_memory_pct": snapshot.memory_used_pct,
                        "gpu_memory_scope": snapshot.memory_scope,
                        "gpu_temperature_c": snapshot.temperature_c,
                        "gpu_temperature_provider": snapshot.temperature_provider,
                    }
                )
        except Exception:
            logger.debug("Direct GPU telemetry fallback failed", exc_info=True)

    state["gpu_available"] = state["gpu_provider"] != "unavailable"
    return RuntimeResourceSnapshot(**state)


def format_gpu_summary(snapshot: RuntimeResourceSnapshot) -> str:
    if not snapshot.gpu_available:
        return "未检测到可用 GPU 指标"
    parts: list[str] = []
    if snapshot.gpu_memory_pct is not None:
        parts.append(f"显存 {snapshot.gpu_memory_pct:.1f}%")
    if snapshot.gpu_temperature_c is not None:
        parts.append(f"温度 {snapshot.gpu_temperature_c:.1f}°C")
    scope_label = "整卡" if snapshot.gpu_memory_scope == "device" else "当前进程"
    parts.append(f"来源 {snapshot.gpu_provider} / {scope_label}")
    return "，".join(parts)


def build_runtime_resource_warnings(
    snapshot: RuntimeResourceSnapshot,
    thresholds: RuntimeGuardThresholds,
) -> tuple[list[str], list[str]]:
    warnings: list[str] = []
    suggestions: list[str] = []
    if not snapshot.gpu_available:
        warnings.append("未检测到可用 GPU 指标，生产推理可能回退到 CPU。")
        suggestions.append("如果现场依赖 GPU 推理，请在项目健康中心执行一键实机自检。")
    if (
        snapshot.gpu_memory_pct is not None
        and snapshot.gpu_memory_pct >= thresholds.gpu_memory_warning_pct
    ):
        warnings.append(
            f"GPU 显存占用 {snapshot.gpu_memory_pct:.1f}%，已达到运行守护关注水位。"
        )
        suggestions.append("建议检查模型缓存、并发推理数量和未释放的推理引擎。")
    if snapshot.inference_degraded:
        warnings.append("推理网关正在执行内存压力降级，推理分辨率已临时缩减。")
        suggestions.append("建议等待系统与 GPU 内存回落，并检查压力周期中的缓存清理记录。")
    elif snapshot.inference_memory_alert_active:
        warnings.append("推理网关检测到持续内存压力，当前处于黄线保护状态。")
        suggestions.append("建议观察系统内存与 GPU 显存是否持续增长。")
    if (
        snapshot.hardware_watchdog_running
        and snapshot.thermal_state in {"yellow", "red", "critical"}
    ):
        warnings.append(
            f"硬件温控看门狗处于 {snapshot.thermal_state} 状态，已启用推理限速保护。"
        )
        suggestions.append("建议改善设备散热，并确认温度回落后看门狗能够自动恢复。")
    return warnings, suggestions


__all__ = [
    "RuntimeGuardThresholds",
    "RuntimeResourceSnapshot",
    "build_runtime_resource_warnings",
    "collect_runtime_resource_snapshot",
    "config_float",
    "config_int",
    "config_sequence",
    "config_value",
    "format_gpu_summary",
]
