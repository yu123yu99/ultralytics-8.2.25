"""运行稳定性、摄像头健康周期报告与生产驾驶舱快照能力。"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, fields
from datetime import datetime, timedelta
from importlib import import_module
from pathlib import Path
from typing import Any

from yolov8.utils.ops_feature_hub_compat_common import _to_bool
from yolov8.utils.ops_feature_hub_records import (
    AlertTicketRecord,
    CameraHealthPeriodReport,
    CameraInferencePolicy,
    ModelReleaseRecord,
    ProductionDashboardSnapshot,
    StabilityInspectionRecord,
    StabilityPeriodReport,
    StabilitySampleRecord,
)
from yolov8.utils.ops_operator import resolve_ops_operator
from yolov8.utils.runtime_resource_snapshot import (
    RuntimeGuardThresholds,
    build_runtime_resource_warnings,
    collect_runtime_resource_snapshot,
    format_gpu_summary,
)


class _LazyFeatureHub:
    """Resolve the compatibility facade only after this module is initialized."""

    def __getattr__(self, name: str) -> Any:
        return getattr(import_module("yolov8.utils.ops_feature_hub"), name)


_hub = _LazyFeatureHub()

__all__ = [
    "record_stability_sample",
    "list_stability_samples",
    "export_stability_samples_csv",
    "generate_stability_period_report",
    "list_stability_period_reports",
    "run_stability_inspection",
    "list_stability_inspections",
    "generate_camera_health_period_report",
    "list_camera_health_period_reports",
    "build_camera_health_history_preview",
    "build_production_dashboard_snapshot",
]


def _stability_path(project_root: str | Path | None = None) -> Path:
    return _hub._ops_center_dir(project_root) / _hub._STABILITY_FILE


def _stability_sample_path(project_root: str | Path | None = None) -> Path:
    return _hub._ops_center_dir(project_root) / _hub._STABILITY_SAMPLE_FILE


def _stability_report_index_path(project_root: str | Path | None = None) -> Path:
    return _hub._ops_center_dir(project_root) / _hub._STABILITY_REPORT_FILE


def _camera_health_report_index_path(project_root: str | Path | None = None) -> Path:
    return _hub._ops_center_dir(project_root) / _hub._CAMERA_HEALTH_REPORT_FILE


def _finite_float(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def _normalized_limit(limit: object) -> int | None:
    if limit is None:
        return None
    try:
        number = int(limit)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if number > 0 else None


def _non_negative_int(value: object, default: int = 0) -> int:
    try:
        number = int(_finite_float(value, float(default)))
    except (TypeError, ValueError, OverflowError):
        number = default
    return max(number, 0)


def _camera_record_fps(record: object) -> float:
    return max(_finite_float(getattr(record, "fps", 0.0), 0.0), 0.0)


def _camera_record_drop_count(record: object) -> int:
    return _non_negative_int(getattr(record, "drop_count", 0), 0)


def _camera_record_online(record: object) -> bool:
    return _to_bool(getattr(record, "online", True), True)


def _camera_record_status(record: object) -> str:
    value = getattr(record, "status", "")
    return "" if value is None else str(value)


def _camera_record_id(record: object) -> str:
    value = getattr(record, "camera_id", "")
    return "" if value is None else str(value).strip()


def _camera_record_is_offline(record: object) -> bool:
    return not _camera_record_online(record) or _camera_record_status(record) in {"离线", "未上报", "信号中断"}


def _camera_report_text(report: object, field: str) -> str:
    value = getattr(report, field, "")
    return "" if value is None else str(value)


def _camera_report_int(report: object, field: str) -> int:
    return _non_negative_int(getattr(report, field, 0), 0)


def _camera_report_float(report: object, field: str) -> float:
    return max(_finite_float(getattr(report, field, 0.0), 0.0), 0.0)


def _camera_degrade_action(record: object) -> str:
    value = getattr(record, "degrade_action", "")
    return "" if value is None else str(value)


def _camera_needs_degrade_action(record: object) -> bool:
    action = _camera_degrade_action(record)
    return bool(action) and not action.startswith("无需")


def _stability_sample_memory_mb(sample: object) -> float:
    return max(_finite_float(getattr(sample, "memory_mb", 0.0), 0.0), 0.0)


def _stability_sample_fps(sample: object) -> float:
    return max(_finite_float(getattr(sample, "fps", 0.0), 0.0), 0.0)


def _stability_sample_error_count(sample: object) -> int:
    return _non_negative_int(getattr(sample, "error_count", 0), 0)


def _stability_sample_warnings(sample: object) -> list[str]:
    warnings = getattr(sample, "warnings", []) or []
    if isinstance(warnings, str):
        warnings = [warnings]
    if not isinstance(warnings, (list, tuple)):
        return []
    return [str(item) for item in warnings if str(item or "").strip()]


def _optional_non_negative_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    number = _finite_float(value, -1.0)
    return number if number >= 0.0 else None


def _stability_sample_optional_float(sample: object, field: str) -> float | None:
    return _optional_non_negative_float(getattr(sample, field, None))


def _counter_delta(samples: list[StabilitySampleRecord], field: str) -> int:
    total = 0
    previous: int | None = None
    for sample in sorted(samples, key=lambda item: item.sampled_at):
        current = _non_negative_int(getattr(sample, field, 0), 0)
        if previous is not None:
            total += current - previous if current >= previous else current
        previous = current
    return total


def _record_from_row(record_type, row: dict[str, Any]):
    allowed = {item.name for item in fields(record_type)}
    return record_type(**{key: value for key, value in row.items() if key in allowed})


def _collect_stability_metrics(
    *,
    app_started_at: float | None = None,
    fps: float = 0.0,
    config: Any = None,
) -> dict[str, Any]:
    warnings: list[str] = []
    sampled_now = time.time()
    started_at = _finite_float(app_started_at, sampled_now) if app_started_at else sampled_now
    fps_value = max(_finite_float(fps, 0.0), 0.0)
    fps = fps_value
    memory_mb = 0.0
    cpu_percent = 0.0
    thread_count = 0
    thresholds = RuntimeGuardThresholds.from_config(config)
    try:
        import psutil

        process = psutil.Process()
        memory_mb = process.memory_info().rss / (1024**2)
        cpu_percent = float(psutil.cpu_percent(interval=0.0))
        thread_count = int(process.num_threads())
    except Exception:
        warnings.append("未安装 psutil，内存、CPU 与线程统计将退回基础采样。")

    resource = collect_runtime_resource_snapshot(config)
    gpu_summary = format_gpu_summary(resource)
    resource_warnings, _suggestions = build_runtime_resource_warnings(
        resource,
        thresholds,
    )
    warnings.extend(resource_warnings)

    if memory_mb > thresholds.memory_warning_mb:
        warnings.append(f"GUI 当前内存占用 {memory_mb:.0f} MB，建议观察是否存在长时间增长。")
    if cpu_percent > thresholds.cpu_warning_pct:
        warnings.append(f"CPU 占用约 {cpu_percent:.0f}%，建议避开高负载时段训练或验证。")
    if fps and fps < thresholds.fps_warning_threshold:
        warnings.append(f"当前 FPS 约 {fps:.1f}，建议检查摄像头、模型大小或推理设备。")

    return {
        "uptime_s": max(time.time() - started_at, 0.0),
        "memory_mb": round(memory_mb, 2),
        "cpu_percent": round(cpu_percent, 1),
        "gpu_summary": gpu_summary,
        "gpu_memory_pct": resource.gpu_memory_pct,
        "gpu_temperature_c": resource.gpu_temperature_c,
        "gpu_provider": resource.gpu_provider,
        "gpu_memory_scope": resource.gpu_memory_scope,
        "thermal_state": resource.thermal_state,
        "inference_memory_alert_active": resource.inference_memory_alert_active,
        "inference_degraded": resource.inference_degraded,
        "inference_pressure_episode_id": resource.inference_pressure_episode_id,
        "inference_cleanup_count": resource.inference_cleanup_count,
        "inference_cleanup_attempt_count": resource.inference_cleanup_attempt_count,
        "fps": float(fps or 0.0),
        "thread_count": int(thread_count or 0),
        "error_count": len(warnings),
        "warnings": warnings,
    }


def _period_bounds(period: str, now: datetime | None = None) -> tuple[datetime, datetime, str]:
    current = now or datetime.now()
    normalized = "weekly" if str(period).lower().startswith("week") else "daily"
    if normalized == "weekly":
        start = datetime(current.year, current.month, current.day) - timedelta(days=current.weekday())
        end = start + timedelta(days=7)
        label = f"{start.strftime('%Y年第%W周')}"
    else:
        start = datetime(current.year, current.month, current.day)
        end = start + timedelta(days=1)
        label = start.strftime("%Y-%m-%d")
    return start, end, label


def record_stability_sample(
    *,
    project_root: str | Path | None = None,
    app_started_at: float | None = None,
    fps: float = 0.0,
    sampled_at: datetime | None = None,
    config: Any = None,
) -> StabilitySampleRecord:
    metrics = _collect_stability_metrics(
        app_started_at=app_started_at,
        fps=fps,
        config=config,
    )
    record = StabilitySampleRecord(sampled_at=_hub._now_text(sampled_at), **metrics)
    path = _stability_sample_path(project_root)
    rows = _hub._read_list_payload(path, "samples")
    rows.insert(0, asdict(record))
    _hub._write_list_payload(path, "samples", rows[:10000])
    return record


def list_stability_samples(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
    start_at: datetime | str | None = None,
    end_at: datetime | str | None = None,
) -> list[StabilitySampleRecord]:
    records: list[StabilitySampleRecord] = []
    for row in _hub._read_list_payload(_stability_sample_path(project_root), "samples"):
        if not isinstance(row, dict):
            continue
        try:
            records.append(_record_from_row(StabilitySampleRecord, row))
        except TypeError:
            continue
    start = start_at if isinstance(start_at, datetime) else _hub._parse_time(start_at)
    end = end_at if isinstance(end_at, datetime) else _hub._parse_time(end_at)
    if start is not None or end is not None:
        filtered: list[StabilitySampleRecord] = []
        for record in records:
            sampled = _hub._parse_time(record.sampled_at)
            if sampled is None:
                continue
            if start is not None and sampled < start:
                continue
            if end is not None and sampled >= end:
                continue
            filtered.append(record)
        records = filtered
    records = sorted(records, key=lambda item: item.sampled_at, reverse=True)
    normalized_limit = _normalized_limit(limit)
    return records[:normalized_limit] if normalized_limit else records


def export_stability_samples_csv(
    *,
    project_root: str | Path | None = None,
    start_at: datetime | str | None = None,
    end_at: datetime | str | None = None,
    limit: int | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Export filtered stability samples as an Excel-friendly UTF-8 CSV file."""
    root = _hub._get_project_root(project_root)
    samples = list_stability_samples(
        project_root=root,
        start_at=start_at,
        end_at=end_at,
        limit=limit,
    )
    generated_at = now or datetime.now()
    export_dir = _hub._ops_center_dir(root) / "stability_exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    csv_path = export_dir / (
        f"stability_samples_{generated_at.strftime('%Y%m%d_%H%M%S_%f')}.csv"
    )
    headers = [
        "采样时间",
        "运行时长(秒)",
        "内存(MB)",
        "CPU(%)",
        "GPU来源",
        "GPU范围",
        "GPU显存(%)",
        "GPU温度(°C)",
        "温控状态",
        "FPS",
        "线程数",
        "内存压力",
        "推理降级",
        "压力周期",
        "缓存清理成功",
        "缓存清理尝试",
        "风险数",
        "风险说明",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = _hub.csv.writer(handle)
        writer.writerow(headers)
        for sample in samples:
            gpu_memory = _stability_sample_optional_float(sample, "gpu_memory_pct")
            gpu_temperature = _stability_sample_optional_float(
                sample,
                "gpu_temperature_c",
            )
            writer.writerow(
                [
                    sample.sampled_at,
                    round(max(_finite_float(sample.uptime_s), 0.0), 2),
                    round(_stability_sample_memory_mb(sample), 2),
                    round(max(_finite_float(sample.cpu_percent), 0.0), 2),
                    sample.gpu_provider,
                    sample.gpu_memory_scope,
                    "" if gpu_memory is None else round(gpu_memory, 2),
                    "" if gpu_temperature is None else round(gpu_temperature, 2),
                    sample.thermal_state,
                    round(_stability_sample_fps(sample), 2),
                    _non_negative_int(sample.thread_count),
                    "是" if _to_bool(sample.inference_memory_alert_active, False) else "否",
                    "是" if _to_bool(sample.inference_degraded, False) else "否",
                    sample.inference_pressure_episode_id,
                    _non_negative_int(sample.inference_cleanup_count),
                    _non_negative_int(sample.inference_cleanup_attempt_count),
                    _stability_sample_error_count(sample),
                    "；".join(str(item) for item in sample.warnings),
                ]
            )
    return {
        "csv_path": str(csv_path),
        "sample_count": len(samples),
        "start_at": "" if start_at is None else str(start_at),
        "end_at": "" if end_at is None else str(end_at),
    }


def generate_stability_period_report(
    *,
    project_root: str | Path | None = None,
    period: str = "daily",
    now: datetime | None = None,
    config: Any = None,
) -> StabilityPeriodReport:
    root = _hub._get_project_root(project_root)
    start, end, label = _period_bounds(period, now)
    normalized = "weekly" if str(period).lower().startswith("week") else "daily"
    samples = [
        item
        for item in list_stability_samples(project_root=root)
        if (parsed := _hub._parse_time(item.sampled_at)) is not None and start <= parsed < end
    ]
    if not samples:
        samples = [
            record_stability_sample(
                project_root=root,
                sampled_at=now,
                config=config,
            )
        ]

    avg_memory = sum(_stability_sample_memory_mb(item) for item in samples) / max(len(samples), 1)
    avg_fps = sum(_stability_sample_fps(item) for item in samples) / max(len(samples), 1)
    gpu_memory_values = [
        value
        for item in samples
        if (value := _stability_sample_optional_float(item, "gpu_memory_pct")) is not None
    ]
    gpu_temperature_values = [
        value
        for item in samples
        if (value := _stability_sample_optional_float(item, "gpu_temperature_c")) is not None
    ]
    avg_gpu_memory = (
        sum(gpu_memory_values) / len(gpu_memory_values) if gpu_memory_values else 0.0
    )
    max_gpu_temperature = max(gpu_temperature_values, default=0.0)
    pressure_sample_count = sum(
        1 for item in samples if _to_bool(item.inference_memory_alert_active, False)
    )
    degraded_sample_count = sum(
        1 for item in samples if _to_bool(item.inference_degraded, False)
    )
    cleanup_success_count = _counter_delta(samples, "inference_cleanup_count")
    cleanup_attempt_count = _counter_delta(samples, "inference_cleanup_attempt_count")
    gpu_providers = sorted(
        {
            str(item.gpu_provider).strip()
            for item in samples
            if str(item.gpu_provider or "").strip() not in {"", "unavailable"}
        }
    )
    max_error = max((_stability_sample_error_count(item) for item in samples), default=0)
    report_dir = _hub._ops_center_dir(root) / "stability_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_id = f"stability_{normalized}_{start.strftime('%Y%m%d')}"
    report_path = report_dir / f"{report_id}.md"

    warning_lines = []
    for item in samples[:24]:
        warnings = _stability_sample_warnings(item)
        if warnings:
            warning_lines.append(f"- {item.sampled_at}：{'；'.join(warnings[:3])}")

    lines = [
        f"# 稳定性{'周报' if normalized == 'weekly' else '日报'}",
        "",
        f"- 周期: {label}",
        f"- 样本数: {len(samples)}",
        f"- 平均内存: {avg_memory:.1f} MB",
        f"- 平均 FPS: {avg_fps:.1f}",
        f"- 平均 GPU 显存: {avg_gpu_memory:.1f}%",
        f"- 最高 GPU 温度: {max_gpu_temperature:.1f}°C",
        f"- 内存压力样本: {pressure_sample_count}",
        f"- 推理降级样本: {degraded_sample_count}",
        f"- 缓存清理: {cleanup_success_count}/{cleanup_attempt_count} 次成功",
        f"- GPU 指标来源: {', '.join(gpu_providers) or '-'}",
        f"- 最高风险数: {max_error}",
        "",
        "## 采样趋势",
    ]
    for item in sorted(samples, key=lambda sample: sample.sampled_at)[-48:]:
        gpu_memory = _stability_sample_optional_float(item, "gpu_memory_pct")
        gpu_temperature = _stability_sample_optional_float(item, "gpu_temperature_c")
        gpu_memory_text = "-" if gpu_memory is None else f"{gpu_memory:.1f}%"
        gpu_temperature_text = (
            "-" if gpu_temperature is None else f"{gpu_temperature:.1f}°C"
        )
        protection = (
            "降级"
            if _to_bool(item.inference_degraded, False)
            else "压力"
            if _to_bool(item.inference_memory_alert_active, False)
            else "正常"
        )
        lines.append(
            f"- {item.sampled_at} | 内存 {_stability_sample_memory_mb(item):.1f} MB | "
            f"GPU {gpu_memory_text} / {gpu_temperature_text} | "
            f"FPS {_stability_sample_fps(item):.1f} | 保护 {protection} | "
            f"风险 {_stability_sample_error_count(item)}"
        )
    lines.extend(["", "## 风险提醒"])
    lines.extend(warning_lines or ["- 暂未发现明显稳定性风险。"])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    record = StabilityPeriodReport(
        report_id=report_id,
        period=normalized,
        generated_at=_hub._now_text(now),
        start_at=_hub._now_text(start),
        end_at=_hub._now_text(end),
        sample_count=len(samples),
        avg_memory_mb=round(avg_memory, 2),
        avg_fps=round(avg_fps, 2),
        avg_gpu_memory_pct=round(avg_gpu_memory, 2),
        max_gpu_temperature_c=round(max_gpu_temperature, 2),
        pressure_sample_count=pressure_sample_count,
        degraded_sample_count=degraded_sample_count,
        cleanup_success_count=cleanup_success_count,
        cleanup_attempt_count=cleanup_attempt_count,
        gpu_providers=gpu_providers,
        max_error_count=max_error,
        report_path=str(report_path),
    )
    rows = _hub._read_list_payload(_stability_report_index_path(root), "reports")
    rows = [row for row in rows if row.get("report_id") != report_id]
    rows.insert(0, asdict(record))
    _hub._write_list_payload(_stability_report_index_path(root), "reports", rows[:400])
    return record


def list_stability_period_reports(
    *,
    project_root: str | Path | None = None,
) -> list[StabilityPeriodReport]:
    records: list[StabilityPeriodReport] = []
    for row in _hub._read_list_payload(_stability_report_index_path(project_root), "reports"):
        if not isinstance(row, dict):
            continue
        try:
            records.append(_record_from_row(StabilityPeriodReport, row))
        except TypeError:
            continue
    return sorted(records, key=lambda item: str(item.generated_at or ""), reverse=True)


def run_stability_inspection(
    *,
    project_root: str | Path | None = None,
    app_started_at: float | None = None,
    fps: float = 0.0,
    config: Any = None,
) -> StabilityInspectionRecord:
    root = _hub._get_project_root(project_root)
    metrics = _collect_stability_metrics(
        app_started_at=app_started_at,
        fps=fps,
        config=config,
    )
    report_dir = _hub._ops_center_dir(root) / "stability_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    checked_at = _hub._now_text()
    report_path = report_dir / f"stability_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    gpu_memory_text = (
        "-" if metrics["gpu_memory_pct"] is None else f"{metrics['gpu_memory_pct']:.1f}%"
    )
    gpu_temperature_text = (
        "-"
        if metrics["gpu_temperature_c"] is None
        else f"{metrics['gpu_temperature_c']:.1f}°C"
    )
    protection_text = (
        "分辨率降级"
        if metrics["inference_degraded"]
        else "黄线保护"
        if metrics["inference_memory_alert_active"]
        else "正常"
    )
    lines = [
        "# 长时间稳定性巡检报告",
        "",
        f"- 巡检时间: {checked_at}",
        f"- GUI 运行时长: {metrics['uptime_s'] / 3600:.2f} 小时",
        f"- 内存占用: {metrics['memory_mb']:.1f} MB",
        f"- CPU 占用: {metrics['cpu_percent']:.1f}%",
        f"- 线程数: {metrics['thread_count']}",
        f"- FPS: {metrics['fps']:.1f}",
        f"- GPU: {metrics['gpu_summary']}",
        f"- GPU 指标来源: {metrics['gpu_provider']} / {metrics['gpu_memory_scope']}",
        f"- GPU 显存: {gpu_memory_text}",
        f"- GPU 温度: {gpu_temperature_text}",
        f"- 硬件温控状态: {metrics['thermal_state']}",
        f"- 推理内存保护: {protection_text}",
        f"- 压力周期: {metrics['inference_pressure_episode_id'] or '-'}",
        f"- 缓存清理: {metrics['inference_cleanup_count']}/{metrics['inference_cleanup_attempt_count']} 次成功",
        "",
        "## 风险提醒",
    ]
    warnings = list(metrics.get("warnings", []) or [])
    if warnings:
        lines.extend(f"- {item}" for item in warnings)
    else:
        lines.append("- 暂未发现明显稳定性风险。")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    record = StabilityInspectionRecord(
        checked_at=checked_at,
        uptime_s=float(metrics["uptime_s"]),
        memory_mb=float(metrics["memory_mb"]),
        cpu_percent=float(metrics["cpu_percent"]),
        gpu_summary=str(metrics["gpu_summary"]),
        gpu_memory_pct=metrics["gpu_memory_pct"],
        gpu_temperature_c=metrics["gpu_temperature_c"],
        gpu_provider=str(metrics["gpu_provider"]),
        gpu_memory_scope=str(metrics["gpu_memory_scope"]),
        thermal_state=str(metrics["thermal_state"]),
        inference_memory_alert_active=bool(metrics["inference_memory_alert_active"]),
        inference_degraded=bool(metrics["inference_degraded"]),
        inference_pressure_episode_id=str(metrics["inference_pressure_episode_id"]),
        inference_cleanup_count=int(metrics["inference_cleanup_count"]),
        inference_cleanup_attempt_count=int(metrics["inference_cleanup_attempt_count"]),
        fps=float(metrics["fps"]),
        thread_count=int(metrics["thread_count"]),
        error_count=int(metrics["error_count"]),
        warnings=warnings,
        report_path=str(report_path),
    )
    rows = _hub._read_list_payload(_stability_path(root), "records")
    rows.insert(0, asdict(record))
    _hub._write_list_payload(_stability_path(root), "records", rows[:200])
    return record


def list_stability_inspections(
    *,
    project_root: str | Path | None = None,
) -> list[StabilityInspectionRecord]:
    records: list[StabilityInspectionRecord] = []
    for row in _hub._read_list_payload(_stability_path(project_root), "records"):
        if not isinstance(row, dict):
            continue
        try:
            records.append(_record_from_row(StabilityInspectionRecord, row))
        except TypeError:
            continue
    return sorted(records, key=lambda item: str(item.checked_at or ""), reverse=True)


def generate_camera_health_period_report(
    *,
    project_root: str | Path | None = None,
    period: str = "daily",
    now: datetime | None = None,
    output_dir: str | Path | None = None,
) -> CameraHealthPeriodReport:
    root = _hub._get_project_root(project_root)
    start, end, label = _period_bounds(period, now)
    normalized = "weekly" if str(period).lower().startswith("week") else "daily"
    snapshots = [
        item
        for item in _hub.list_camera_health_snapshots(project_root=root)
        if (parsed := _hub._parse_time(item.get("checked_at", ""))) is not None and start <= parsed < end
    ]
    flattened = [record for item in snapshots for record in item.get("records", []) or []]
    average_fps = sum(_camera_record_fps(item) for item in flattened) / max(len(flattened), 1)
    total_drop_count = sum(_camera_record_drop_count(item) for item in flattened)
    offline_event_count = sum(1 for item in flattened if _camera_record_is_offline(item))
    degrade_action_count = sum(
        1 for item in flattened if _camera_needs_degrade_action(item)
    )
    camera_count = len({camera_id for item in flattened if (camera_id := _camera_record_id(item))})

    out_dir = Path(output_dir) if output_dir else _hub._ops_center_dir(root) / "camera_health_reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_id = f"camera_health_{normalized}_{start.strftime('%Y%m%d')}"
    markdown_path = out_dir / f"{report_id}.md"
    json_path = out_dir / f"{report_id}.json"

    trend_lines = []
    for snapshot in sorted(snapshots, key=lambda item: item.get("checked_at", ""))[-24:]:
        records = snapshot.get("records", []) or []
        avg_fps = sum(_camera_record_fps(item) for item in records) / max(len(records), 1)
        drop_count = sum(_camera_record_drop_count(item) for item in records)
        offline_count = sum(1 for item in records if _camera_record_is_offline(item))
        degrade_count = sum(
            1 for item in records if _camera_needs_degrade_action(item)
        )
        trend_lines.append(
            f"- {snapshot.get('checked_at', '-')} | 平均 FPS {avg_fps:.1f} | "
            f"掉帧 {drop_count} | 断流/离线 {offline_count} | 降级动作 {degrade_count}"
        )

    action_lines = []
    for record in flattened[:24]:
        if _camera_needs_degrade_action(record):
            action_lines.append(
                f"- {record.checked_at} | {record.camera_label} | {record.status} | {_camera_degrade_action(record)}"
            )

    lines = [
        f"# 摄像头健康历史{'周报' if normalized == 'weekly' else '日报'}",
        "",
        f"- 周期: {label}",
        f"- 快照数: {len(snapshots)}",
        f"- 涉及摄像头: {camera_count}",
        f"- 平均 FPS: {average_fps:.1f}",
        f"- 总掉帧数: {total_drop_count}",
        f"- 断流/离线次数: {offline_event_count}",
        f"- 降级动作次数: {degrade_action_count}",
        "",
        "## 趋势",
        *(trend_lines or ["- 当前周期内暂无摄像头健康快照。"]),
        "",
        "## 最近降级动作",
        *(action_lines or ["- 当前周期内暂无自动降级动作。"]),
    ]
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    record = CameraHealthPeriodReport(
        report_id=report_id,
        period=normalized,
        generated_at=_hub._now_text(now),
        start_at=_hub._now_text(start),
        end_at=_hub._now_text(end),
        markdown_path=str(markdown_path),
        json_path=str(json_path),
        snapshot_count=len(snapshots),
        camera_count=camera_count,
        average_fps=round(average_fps, 2),
        total_drop_count=total_drop_count,
        offline_event_count=offline_event_count,
        degrade_action_count=degrade_action_count,
    )
    _hub._write_json(
        json_path,
        asdict(record)
        | {
            "trend_lines": trend_lines,
            "recent_actions": action_lines,
        },
    )
    rows = _hub._read_list_payload(_camera_health_report_index_path(root), "reports")
    rows = [row for row in rows if row.get("report_id") != report_id]
    rows.insert(0, asdict(record))
    _hub._write_list_payload(_camera_health_report_index_path(root), "reports", rows[:120])
    return record


def list_camera_health_period_reports(
    *,
    project_root: str | Path | None = None,
) -> list[CameraHealthPeriodReport]:
    records: list[CameraHealthPeriodReport] = []
    for row in _hub._read_list_payload(_camera_health_report_index_path(project_root), "reports"):
        if not isinstance(row, dict):
            continue
        try:
            records.append(CameraHealthPeriodReport(**row))
        except TypeError:
            continue
    return sorted(records, key=lambda item: _camera_report_text(item, "generated_at"), reverse=True)


def build_camera_health_history_preview(
    *,
    project_root: str | Path | None = None,
    snapshot_limit: int = 6,
) -> str:
    snapshots = _hub.list_camera_health_snapshots(project_root=project_root, limit=_normalized_limit(snapshot_limit))
    reports = list_camera_health_period_reports(project_root=project_root)[:4]
    lines = [
        "摄像头健康历史中心",
        "",
        "最近快照：",
    ]
    if not snapshots:
        lines.append("- 暂无摄像头健康快照。")
    for snapshot in snapshots:
        records = snapshot.get("records", []) or []
        avg_fps = sum(_camera_record_fps(item) for item in records) / max(len(records), 1)
        drop_count = sum(_camera_record_drop_count(item) for item in records)
        offline_count = sum(1 for item in records if _camera_record_is_offline(item))
        degrade_count = sum(
            1 for item in records if _camera_needs_degrade_action(item)
        )
        lines.append(
            f"- {snapshot.get('checked_at', '-')} | 平均 FPS {avg_fps:.1f} | 掉帧 {drop_count} | "
            f"断流/离线 {offline_count} | 降级动作 {degrade_count}"
        )
    lines.extend(["", "最近日报 / 周报："])
    if not reports:
        lines.append("- 暂无日报或周报。")
    for report in reports:
        lines.append(
            f"- {_camera_report_text(report, 'generated_at')} | {_camera_report_text(report, 'period')} | "
            f"快照 {_camera_report_int(report, 'snapshot_count')} | "
            f"摄像头 {_camera_report_int(report, 'camera_count')} | "
            f"平均 FPS {_camera_report_float(report, 'average_fps'):.1f}"
        )
    return "\n".join(lines).strip()


def _build_alert_top_categories(tickets: list[AlertTicketRecord], now_dt: datetime) -> list[dict[str, Any]]:
    today = now_dt.strftime("%Y-%m-%d")
    counts: dict[str, int] = {}
    for ticket in tickets:
        if not str(ticket.created_at or ticket.updated_at).startswith(today):
            continue
        for category in _hub._split_alert_categories(ticket.category or ticket.rule_name):
            counts[category] = counts.get(category, 0) + 1
    return [
        {"category": category, "count": count}
        for category, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:8]
    ]


def _build_abnormal_camera_rank(
    tickets: list[AlertTicketRecord],
    policies: list[CameraInferencePolicy],
) -> list[dict[str, Any]]:
    policy_map = {item.camera_id: item for item in policies}
    stats: dict[str, dict[str, Any]] = {}
    for ticket in tickets:
        camera_id = ticket.camera_id or "未绑定摄像头"
        bucket = stats.setdefault(
            camera_id,
            {
                "camera_id": camera_id,
                "camera_label": policy_map.get(camera_id).camera_label if camera_id in policy_map else camera_id,
                "open_count": 0,
                "high_count": 0,
                "total_count": 0,
                "score": 0,
            },
        )
        bucket["total_count"] += 1
        if ticket.status in ("待处理", "处理中"):
            bucket["open_count"] += 1
            bucket["score"] += 3
        if ticket.severity == "高":
            bucket["high_count"] += 1
            bucket["score"] += 2
        bucket["score"] += 1
    for policy in policies:
        if not policy.enabled:
            stats.setdefault(
                policy.camera_id,
                {
                    "camera_id": policy.camera_id,
                    "camera_label": policy.camera_label or policy.camera_id,
                    "open_count": 0,
                    "high_count": 0,
                    "total_count": 0,
                    "score": 2,
                    "reason": "策略已停用",
                },
            )
    return sorted(stats.values(), key=lambda item: (-int(item.get("score", 0)), str(item.get("camera_id", ""))))[:8]


def _build_release_timeline(records: list[ModelReleaseRecord]) -> list[dict[str, Any]]:
    timeline: list[dict[str, Any]] = []
    default_operator = resolve_ops_operator()
    for record in records[:10]:
        timeline.append(
            {
                "time": record.rolled_back_at or record.released_at,
                "model": Path(record.model_path).name if record.model_path else "-",
                "stage": "已回滚" if record.rolled_back else record.stage,
                "approved_by": record.approved_by or record.operator or default_operator,
                "signature": record.release_signature or "-",
                "note": record.rollback_reason if record.rolled_back else record.note,
            }
        )
    return timeline


def build_production_dashboard_snapshot(
    *,
    project_root: str | Path | None = None,
) -> ProductionDashboardSnapshot:
    now_dt = datetime.now()
    releases = _hub.list_model_release_records(project_root=project_root)
    tickets = _hub.list_alert_tickets(project_root=project_root)
    policies = _hub.list_camera_inference_policies(project_root=project_root)
    schedules = _hub.list_training_schedule_records(project_root=project_root)
    quality_records = _hub.list_dataset_quality_rankings(project_root=project_root)
    report_records = _hub.list_validation_report_records(project_root=project_root, limit=1)
    stability_records = list_stability_inspections(project_root=project_root)
    stability_samples = list_stability_samples(project_root=project_root, limit=48)
    backups = _hub.list_site_backup_records(project_root=project_root)
    queue_waiting = len(_hub.list_resource_queue_items(project_root=project_root, status="等待资源"))

    latest_validation_model = ""
    latest_validation_map50 = 0.0
    if report_records:
        latest = report_records[0]
        latest_validation_model = Path(latest.model_path).name
        latest_validation_map50 = _hub._to_float(latest.metrics.get("mAP50", latest.metrics.get("map50", 0.0)))

    due_count = 0
    for item in schedules:
        next_run = _hub._parse_time(item.next_run_at)
        if next_run is not None and next_run <= now_dt:
            due_count += 1

    best_dataset = quality_records[0] if quality_records else None
    latest_stability = stability_records[0] if stability_records else None
    trend_reports = _hub.list_validation_report_records(project_root=project_root, limit=12)
    validation_trend = [
        {
            "time": item.generated_at,
            "model": Path(item.model_path).name if item.model_path else "-",
            "mAP50": _hub._to_float(item.metrics.get("mAP50", item.metrics.get("map50", 0.0))),
        }
        for item in reversed(trend_reports)
    ]
    stability_trend = [
        {
            "time": item.sampled_at,
            "fps": item.fps,
            "memory_mb": item.memory_mb,
            "error_count": item.error_count,
        }
        for item in reversed(stability_samples)
    ]
    return ProductionDashboardSnapshot(
        generated_at=_hub._now_text(now_dt),
        camera_total=len(policies),
        camera_policy_enabled=sum(1 for item in policies if item.enabled),
        latest_model=releases[0].model_path if releases else "",
        model_release_count=len(releases),
        alert_ticket_total=len(tickets),
        alert_ticket_open=sum(1 for item in tickets if item.status in ("待处理", "处理中")),
        latest_validation_model=latest_validation_model,
        latest_validation_map50=latest_validation_map50,
        best_dataset_name=(Path(best_dataset.image_dir).parent.name if best_dataset else ""),
        best_dataset_score=(best_dataset.score if best_dataset else 0.0),
        schedule_total=len(schedules),
        due_schedule_total=due_count,
        latest_stability_status=(
            "有风险" if latest_stability and latest_stability.error_count else ("稳定" if latest_stability else "未巡检")
        ),
        latest_backup_dir=backups[0].backup_dir if backups else "",
        validation_trend=validation_trend,
        stability_trend=stability_trend,
        alert_top_categories=_build_alert_top_categories(tickets, now_dt),
        abnormal_cameras=_build_abnormal_camera_rank(tickets, policies),
        release_timeline=_build_release_timeline(releases),
        resource_queue_waiting=queue_waiting,
    )
