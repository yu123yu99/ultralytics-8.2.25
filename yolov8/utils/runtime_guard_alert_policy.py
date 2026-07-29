"""Configurable sustained-trend policies for Runtime Guard alert linkage."""

from __future__ import annotations

import math
import logging
from dataclasses import dataclass
from typing import Any, Iterable

from yolov8.utils.runtime_resource_snapshot import config_float, config_int, config_value


logger = logging.getLogger(__name__)


_POLICY_CONFIG_KEYS = {
    "sample_window": "runtime_guard.alert_sample_window",
    "memory_growth_mb": "runtime_guard.alert_memory_growth_mb",
    "max_threads": "runtime_guard.alert_max_threads",
    "min_fps": "runtime_guard.alert_min_fps",
    "consecutive_samples": "runtime_guard.alert_consecutive_samples",
    "gpu_memory_pct": "runtime_guard.alert_gpu_memory_pct",
    "gpu_temperature_c": "runtime_guard.alert_gpu_temperature_c",
    "pressure_samples": "runtime_guard.alert_pressure_samples",
    "cooldown_minutes": "runtime_guard.alert_cooldown_minutes",
}


def _optional_float(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0.0 else None


def _record_flag(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _config_bool(config: Any, key: str, default: bool) -> bool:
    value = config_value(config, key, default)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
        return default
    return bool(value)


def _normalized_route_values(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        candidates = value.split(",")
    elif isinstance(value, (list, tuple, set)):
        candidates = value
    else:
        return ()
    return tuple(
        dict.fromkeys(
            text
            for item in candidates
            if (text := str(item or "").strip())
        )
    )


@dataclass(frozen=True, slots=True)
class RuntimeGuardEscalationRoute:
    """One configured duty route for a notification dead-letter cycle."""

    min_cycle: int
    escalation_level: int
    assignee: str = ""
    channels: tuple[str, ...] = ()
    severities: tuple[str, ...] = ()

    def matches(
        self,
        *,
        cycle: int,
        severity: str,
        failed_channels: Iterable[str],
    ) -> bool:
        failed = {str(channel or "").strip().lower() for channel in failed_channels}
        route_channels = {channel.lower() for channel in self.channels}
        return (
            cycle >= self.min_cycle
            and (not self.severities or severity in self.severities)
            and (not route_channels or bool(failed & route_channels))
        )


def _load_escalation_routes(config: Any) -> tuple[RuntimeGuardEscalationRoute, ...]:
    raw_routes = config_value(
        config,
        "runtime_guard.notification_dead_letter_routes",
        (),
    )
    if not isinstance(raw_routes, (list, tuple)):
        return ()
    routes: list[RuntimeGuardEscalationRoute] = []
    for raw in raw_routes:
        if not isinstance(raw, dict):
            continue
        try:
            min_cycle = max(int(raw.get("min_cycle", 1) or 1), 1)
            escalation_level = max(
                int(raw.get("escalation_level", min_cycle) or min_cycle),
                1,
            )
        except (TypeError, ValueError, OverflowError):
            continue
        routes.append(
            RuntimeGuardEscalationRoute(
                min_cycle=min_cycle,
                escalation_level=escalation_level,
                assignee=str(raw.get("assignee", "") or "").strip(),
                channels=_normalized_route_values(raw.get("channels", ())),
                severities=_normalized_route_values(raw.get("severities", ())),
            )
        )
    return tuple(sorted(routes, key=lambda route: (route.min_cycle, route.escalation_level)))


@dataclass(frozen=True, slots=True)
class RuntimeGuardAlertPolicy:
    sample_window: int
    memory_growth_mb: float
    max_threads: int
    min_fps: float
    consecutive_samples: int
    gpu_memory_pct: float
    gpu_temperature_c: float
    pressure_samples: int
    cooldown_minutes: float

    @classmethod
    def from_config(cls, config: Any = None) -> "RuntimeGuardAlertPolicy":
        return cls(
            sample_window=max(
                config_int(config, "runtime_guard.alert_sample_window", 12),
                2,
            ),
            memory_growth_mb=max(
                config_float(config, "runtime_guard.alert_memory_growth_mb", 512.0),
                0.0,
            ),
            max_threads=max(
                config_int(config, "runtime_guard.alert_max_threads", 80),
                1,
            ),
            min_fps=max(
                config_float(config, "runtime_guard.alert_min_fps", 5.0),
                0.0,
            ),
            consecutive_samples=max(
                config_int(config, "runtime_guard.alert_consecutive_samples", 3),
                2,
            ),
            gpu_memory_pct=max(
                config_float(config, "runtime_guard.alert_gpu_memory_pct", 85.0),
                0.0,
            ),
            gpu_temperature_c=max(
                config_float(config, "runtime_guard.alert_gpu_temperature_c", 75.0),
                0.0,
            ),
            pressure_samples=max(
                config_int(config, "runtime_guard.alert_pressure_samples", 3),
                2,
            ),
            cooldown_minutes=max(
                config_float(config, "runtime_guard.alert_cooldown_minutes", 30.0),
                0.0,
            ),
        )

    def to_config_values(self) -> dict[str, int | float]:
        return {
            "sample_window": self.sample_window,
            "memory_growth_mb": self.memory_growth_mb,
            "max_threads": self.max_threads,
            "min_fps": self.min_fps,
            "consecutive_samples": self.consecutive_samples,
            "gpu_memory_pct": self.gpu_memory_pct,
            "gpu_temperature_c": self.gpu_temperature_c,
            "pressure_samples": self.pressure_samples,
            "cooldown_minutes": self.cooldown_minutes,
        }


def _required_finite(values: dict[str, object], key: str) -> float:
    try:
        number = float(values[key])
    except KeyError as exc:
        raise ValueError(f"缺少告警策略参数: {key}") from exc
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"告警策略参数 {key} 必须是有效数字") from exc
    if not math.isfinite(number):
        raise ValueError(f"告警策略参数 {key} 必须是有限数字")
    return number


def validate_runtime_guard_alert_policy(
    values: dict[str, object],
) -> RuntimeGuardAlertPolicy:
    """Validate editable policy values and return a normalized policy."""
    sample_window = int(_required_finite(values, "sample_window"))
    memory_growth_mb = _required_finite(values, "memory_growth_mb")
    max_threads = int(_required_finite(values, "max_threads"))
    min_fps = _required_finite(values, "min_fps")
    consecutive_samples = int(_required_finite(values, "consecutive_samples"))
    gpu_memory_pct = _required_finite(values, "gpu_memory_pct")
    gpu_temperature_c = _required_finite(values, "gpu_temperature_c")
    pressure_samples = int(_required_finite(values, "pressure_samples"))
    cooldown_minutes = _required_finite(values, "cooldown_minutes")

    if sample_window < 2:
        raise ValueError("采样窗口至少为 2")
    if memory_growth_mb < 0.0:
        raise ValueError("内存增长阈值不能小于 0")
    if max_threads < 1:
        raise ValueError("线程阈值至少为 1")
    if min_fps < 0.0:
        raise ValueError("FPS 阈值不能小于 0")
    if not 0.0 <= gpu_memory_pct <= 100.0:
        raise ValueError("GPU 显存阈值必须在 0 到 100 之间")
    if not 0.0 <= gpu_temperature_c <= 150.0:
        raise ValueError("GPU 温度阈值必须在 0 到 150 之间")
    if not 2 <= consecutive_samples <= sample_window:
        raise ValueError("连续异常次数必须介于 2 和采样窗口之间")
    if not 2 <= pressure_samples <= sample_window:
        raise ValueError("压力持续次数必须介于 2 和采样窗口之间")
    if cooldown_minutes < 0.0:
        raise ValueError("告警冷却时间不能小于 0")

    return RuntimeGuardAlertPolicy(
        sample_window=sample_window,
        memory_growth_mb=memory_growth_mb,
        max_threads=max_threads,
        min_fps=min_fps,
        consecutive_samples=consecutive_samples,
        gpu_memory_pct=gpu_memory_pct,
        gpu_temperature_c=gpu_temperature_c,
        pressure_samples=pressure_samples,
        cooldown_minutes=cooldown_minutes,
    )


def save_runtime_guard_alert_policy(
    config: Any,
    values: dict[str, object],
) -> RuntimeGuardAlertPolicy:
    """Validate and persist a policy, restoring in-memory values on failure."""
    if config is None or not callable(getattr(config, "set", None)):
        raise TypeError("配置管理器不支持写入")
    policy = validate_runtime_guard_alert_policy(values)
    normalized = policy.to_config_values()
    previous = {
        key: config.get(config_key, None)
        for key, config_key in _POLICY_CONFIG_KEYS.items()
    }
    try:
        for key, config_key in _POLICY_CONFIG_KEYS.items():
            config.set(config_key, normalized[key])
        save_result = config.save()
        if save_result is False:
            raise OSError("配置文件保存失败")
    except Exception:
        for key, config_key in _POLICY_CONFIG_KEYS.items():
            try:
                config.set(config_key, previous[key])
            except Exception as rollback_exc:
                logger.critical("Failed to restore runtime-guard config key %s: %s", config_key, rollback_exc)
        raise
    return policy


@dataclass(frozen=True, slots=True)
class RuntimeGuardNotificationRetryPolicy:
    max_attempts: int
    cooldown_sec: float
    pending_timeout_sec: float
    auto_retry_enabled: bool
    auto_retry_batch_size: int
    health_window_minutes: float
    health_min_samples: int
    health_failure_rate_warning: float
    delivery_history_limit: int
    delivery_sla_ms: float
    dead_letter_escalation_enabled: bool
    dead_letter_escalation_level: int
    dead_letter_sla_status: str
    dead_letter_requeue_sla_status: str
    delivery_recovered_sla_status: str
    dead_letter_routes: tuple[RuntimeGuardEscalationRoute, ...]

    @classmethod
    def from_config(cls, config: Any = None) -> "RuntimeGuardNotificationRetryPolicy":
        return cls(
            max_attempts=max(
                config_int(
                    config,
                    "runtime_guard.notification_retry_max_attempts",
                    3,
                ),
                1,
            ),
            cooldown_sec=max(
                config_float(
                    config,
                    "runtime_guard.notification_retry_cooldown_sec",
                    30.0,
                ),
                0.0,
            ),
            pending_timeout_sec=max(
                config_float(
                    config,
                    "runtime_guard.notification_pending_timeout_sec",
                    120.0,
                ),
                1.0,
            ),
            auto_retry_enabled=_config_bool(
                config,
                "runtime_guard.notification_auto_retry_enabled",
                True,
            ),
            auto_retry_batch_size=max(
                config_int(
                    config,
                    "runtime_guard.notification_auto_retry_batch_size",
                    10,
                ),
                1,
            ),
            health_window_minutes=max(
                config_float(
                    config,
                    "runtime_guard.notification_health_window_minutes",
                    1440.0,
                ),
                1.0,
            ),
            health_min_samples=max(
                config_int(
                    config,
                    "runtime_guard.notification_health_min_samples",
                    3,
                ),
                1,
            ),
            health_failure_rate_warning=min(
                max(
                    config_float(
                        config,
                        "runtime_guard.notification_health_failure_rate_warning",
                        0.25,
                    ),
                    0.0,
                ),
                1.0,
            ),
            delivery_history_limit=max(
                config_int(
                    config,
                    "runtime_guard.notification_delivery_history_limit",
                    5000,
                ),
                1,
            ),
            delivery_sla_ms=max(
                config_float(
                    config,
                    "runtime_guard.notification_delivery_sla_ms",
                    30000.0,
                ),
                0.0,
            ),
            dead_letter_escalation_enabled=_config_bool(
                config,
                "runtime_guard.notification_dead_letter_escalation_enabled",
                True,
            ),
            dead_letter_escalation_level=max(
                config_int(
                    config,
                    "runtime_guard.notification_dead_letter_escalation_level",
                    1,
                ),
                1,
            ),
            dead_letter_sla_status=str(
                config_value(
                    config,
                    "runtime_guard.notification_dead_letter_sla_status",
                    "通知死信",
                )
                or "通知死信"
            ).strip(),
            dead_letter_requeue_sla_status=str(
                config_value(
                    config,
                    "runtime_guard.notification_dead_letter_requeue_sla_status",
                    "死信重投",
                )
                or "死信重投"
            ).strip(),
            delivery_recovered_sla_status=str(
                config_value(
                    config,
                    "runtime_guard.notification_delivery_recovered_sla_status",
                    "通知恢复",
                )
                or "通知恢复"
            ).strip(),
            dead_letter_routes=_load_escalation_routes(config),
        )


def select_runtime_guard_dead_letter_route(
    event: object,
    policy: RuntimeGuardNotificationRetryPolicy,
) -> RuntimeGuardEscalationRoute:
    """Choose the most advanced configured route matching one dead letter."""
    cycle = max(
        int(getattr(event, "notification_dead_letter_cycle", 0) or 0),
        int(getattr(event, "notification_requeue_count", 0) or 0) + 1,
        1,
    )
    matching = [
        route
        for route in policy.dead_letter_routes
        if route.matches(
            cycle=cycle,
            severity=str(getattr(event, "severity", "") or "").strip(),
            failed_channels=getattr(event, "notification_failed_channels", ()) or (),
        )
    ]
    if matching:
        return max(
            matching,
            key=lambda route: (route.min_cycle, route.escalation_level),
        )
    return RuntimeGuardEscalationRoute(
        min_cycle=1,
        escalation_level=policy.dead_letter_escalation_level,
    )


@dataclass(frozen=True, slots=True)
class RuntimeGuardTrendIssue:
    category: str
    severity: str
    summary: str
    details: str
    metric_value: float
    suggestions: tuple[str, ...]


def _ordered_samples(samples: Iterable[object]) -> list[object]:
    return sorted(
        samples,
        key=lambda item: str(getattr(item, "sampled_at", "") or ""),
    )


def _consecutive_metric_values(
    samples: list[object],
    attribute: str,
    count: int,
    threshold: float,
) -> list[float]:
    if len(samples) < count:
        return []
    values = [
        _optional_float(getattr(sample, attribute, None))
        for sample in samples[-count:]
    ]
    if any(value is None or value < threshold for value in values):
        return []
    return [float(value) for value in values if value is not None]


def evaluate_runtime_guard_trends(
    samples: Iterable[object],
    policy: RuntimeGuardAlertPolicy,
) -> list[RuntimeGuardTrendIssue]:
    """Evaluate latest and sustained resource risks without persistence side effects."""
    ordered = _ordered_samples(samples)[-policy.sample_window :]
    if not ordered:
        return []

    latest = ordered[-1]
    oldest = ordered[0]
    latest_at = str(getattr(latest, "sampled_at", "") or "-")
    issues: list[RuntimeGuardTrendIssue] = []

    latest_memory = _optional_float(getattr(latest, "memory_mb", None))
    oldest_memory = _optional_float(getattr(oldest, "memory_mb", None))
    if latest_memory is not None and oldest_memory is not None and len(ordered) >= 2:
        memory_delta = latest_memory - oldest_memory
        if memory_delta >= policy.memory_growth_mb:
            issues.append(
                RuntimeGuardTrendIssue(
                    category="内存持续增长",
                    severity="高",
                    summary=f"运行守护发现内存较采样窗口起点增长 {memory_delta:.1f} MB",
                    details=(
                        f"起点 {oldest_memory:.1f} MB，最新 {latest_memory:.1f} MB，"
                        f"采样时间 {latest_at}"
                    ),
                    metric_value=memory_delta,
                    suggestions=(
                        "请优先检查视频流、推理线程和结果缓存是否持续累积。",
                        "建议导出稳定性 CSV，并保留最近运行守护日报用于远程排查。",
                    ),
                )
            )

    latest_threads = int(_optional_float(getattr(latest, "thread_count", 0)) or 0)
    if latest_threads >= policy.max_threads:
        issues.append(
            RuntimeGuardTrendIssue(
                category="线程过多",
                severity="高",
                summary=f"运行守护发现线程数达到 {latest_threads}",
                details=(
                    f"线程阈值 {policy.max_threads}，最新采样时间 {latest_at}"
                ),
                metric_value=float(latest_threads),
                suggestions=(
                    "请检查训练、验证、消息推送或摄像头流线程是否重复启动。",
                    "建议关闭非必要页面后重新采样，确认线程数是否回落。",
                ),
            )
        )

    latest_fps = _optional_float(getattr(latest, "fps", None))
    if latest_fps is not None and 0.0 < latest_fps < policy.min_fps:
        issues.append(
            RuntimeGuardTrendIssue(
                category="FPS 过低",
                severity="中",
                summary=f"运行守护发现现场 FPS 仅 {latest_fps:.1f}",
                details=f"FPS 阈值 {policy.min_fps:.1f}，最新采样时间 {latest_at}",
                metric_value=latest_fps,
                suggestions=(
                    "请检查摄像头网络、模型大小、推理设备和后台训练任务是否占用资源。",
                    "建议结合资源趋势核对显存与温度是否同步升高。",
                ),
            )
        )

    gpu_values = _consecutive_metric_values(
        ordered,
        "gpu_memory_pct",
        policy.consecutive_samples,
        policy.gpu_memory_pct,
    )
    if gpu_values:
        average_gpu = sum(gpu_values) / len(gpu_values)
        issues.append(
            RuntimeGuardTrendIssue(
                category="GPU 显存持续偏高",
                severity="高",
                summary=(
                    f"GPU 显存连续 {len(gpu_values)} 次采样高于 "
                    f"{policy.gpu_memory_pct:.1f}%"
                ),
                details=(
                    f"窗口平均 {average_gpu:.1f}%，最新 {gpu_values[-1]:.1f}%，"
                    f"采样时间 {latest_at}"
                ),
                metric_value=average_gpu,
                suggestions=(
                    "请检查模型缓存、批大小和并发推理任务是否超出显存容量。",
                    "建议降低输入分辨率或清理不再使用的模型缓存。",
                ),
            )
        )

    temperature_values = _consecutive_metric_values(
        ordered,
        "gpu_temperature_c",
        policy.consecutive_samples,
        policy.gpu_temperature_c,
    )
    if temperature_values:
        maximum_temperature = max(temperature_values)
        issues.append(
            RuntimeGuardTrendIssue(
                category="GPU 温度持续偏高",
                severity="高",
                summary=(
                    f"GPU 温度连续 {len(temperature_values)} 次采样高于 "
                    f"{policy.gpu_temperature_c:.1f}°C"
                ),
                details=(
                    f"窗口最高 {maximum_temperature:.1f}°C，"
                    f"最新 {temperature_values[-1]:.1f}°C，采样时间 {latest_at}"
                ),
                metric_value=maximum_temperature,
                suggestions=(
                    "请检查散热、风扇状态和设备周围通风条件。",
                    "建议降低并发负载，并观察温度是否在后续采样中回落。",
                ),
            )
        )

    pressure_tail = ordered[-policy.pressure_samples :]
    pressure_flags = [
        _record_flag(getattr(sample, "inference_memory_alert_active", False))
        or _record_flag(getattr(sample, "inference_degraded", False))
        for sample in pressure_tail
    ]
    if len(pressure_tail) == policy.pressure_samples and all(pressure_flags):
        degraded_count = sum(
            _record_flag(getattr(sample, "inference_degraded", False))
            for sample in pressure_tail
        )
        issues.append(
            RuntimeGuardTrendIssue(
                category="推理内存压力持续",
                severity="高" if degraded_count else "中",
                summary=f"推理内存压力已连续出现 {policy.pressure_samples} 次采样",
                details=(
                    f"降级样本 {degraded_count}/{policy.pressure_samples}，"
                    f"最新采样时间 {latest_at}"
                ),
                metric_value=float(policy.pressure_samples),
                suggestions=(
                    "请检查系统内存和 GPU 显存占用，并确认缓存清理是否生效。",
                    "建议暂停非关键推理任务，直至压力状态稳定恢复。",
                ),
            )
        )

    return issues


__all__ = [
    "RuntimeGuardAlertPolicy",
    "RuntimeGuardEscalationRoute",
    "RuntimeGuardNotificationRetryPolicy",
    "RuntimeGuardTrendIssue",
    "evaluate_runtime_guard_trends",
    "save_runtime_guard_alert_policy",
    "select_runtime_guard_dead_letter_route",
    "validate_runtime_guard_alert_policy",
]
