#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""长期运行守护中心的运行时快照与展示辅助。"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterator

from PySide6.QtCore import QObject, QThread, QTimer
from PySide6.QtWidgets import QApplication, QWidget

from yolov8.utils.runtime_resource_snapshot import (
    RuntimeGuardThresholds,
    build_runtime_resource_warnings,
    collect_runtime_resource_snapshot,
    format_gpu_summary,
)


@dataclass(slots=True)
class RuntimeGuardSnapshot:
    """GUI 运行时对象与资源快照。"""

    checked_at: str
    uptime_s: float = 0.0
    memory_mb: float = 0.0
    cpu_percent: float = 0.0
    gpu_summary: str = "未检测到 CUDA"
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
    fps: float = 0.0
    top_level_windows: int = 0
    qt_widget_count: int = 0
    qtimer_count: int = 0
    active_qtimer_count: int = 0
    qthread_count: int = 0
    running_qthread_count: int = 0
    python_thread_count: int = 0
    tray_count: int = 0
    video_thread_running: bool = False
    startup_thread_running: bool = False
    control_scan_threads: int = 0
    warnings: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)

    @property
    def status_text(self) -> str:
        if self.warnings:
            return f"需要关注 {len(self.warnings)} 项"
        return "运行平稳"

    @property
    def has_gpu_metrics(self) -> bool:
        return self.gpu_available or "CUDA 可用" in self.gpu_summary


def format_duration(seconds: float) -> str:
    """把秒数格式化为中文运行时长。"""
    total = max(int(seconds), 0)
    days, remainder = divmod(total, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, _seconds = divmod(remainder, 60)
    if days:
        return f"{days} 天 {hours} 小时"
    if hours:
        return f"{hours} 小时 {minutes} 分钟"
    return f"{minutes} 分钟"


def _iter_qobjects(root: QObject | None) -> Iterator[QObject]:
    seen: set[int] = set()
    stack = [root] if root is not None else []
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        yield obj
        try:
            stack.extend(obj.children())
        except RuntimeError:
            continue


def _is_thread_running(thread_obj) -> bool:
    try:
        return bool(thread_obj is not None and thread_obj.isRunning())
    except RuntimeError:
        return False


def collect_runtime_guard_snapshot(
    *,
    app_started_at: float | None = None,
    fps: float = 0.0,
    config: Any = None,
) -> RuntimeGuardSnapshot:
    """采集 GUI 运行时、Qt 对象、线程、定时器、内存与显存状态。"""
    checked_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    warnings: list[str] = []
    suggestions: list[str] = []
    memory_mb = 0.0
    cpu_percent = 0.0
    thresholds = RuntimeGuardThresholds.from_config(config)

    try:
        import psutil

        process = psutil.Process()
        memory_mb = process.memory_info().rss / (1024 ** 2)
        cpu_percent = float(psutil.cpu_percent(interval=0.0))
    except Exception:
        warnings.append("未安装 psutil，内存、CPU 与线程统计只能使用基础信息。")
        suggestions.append("建议在项目环境中安装 psutil，用于长期运行资源采样。")

    resource_snapshot = collect_runtime_resource_snapshot(config)
    runtime_state = resource_snapshot.to_dict()
    gpu_summary = format_gpu_summary(resource_snapshot)
    resource_warnings, resource_suggestions = build_runtime_resource_warnings(
        resource_snapshot,
        thresholds,
    )
    warnings.extend(resource_warnings)
    suggestions.extend(resource_suggestions)

    app = QApplication.instance()
    top_levels = list(app.topLevelWidgets()) if app is not None else []
    roots: list[QObject] = []
    if app is not None:
        roots.append(app)
    roots.extend(top_levels)

    widget_ids: set[int] = set()
    timer_ids: set[int] = set()
    active_timer_ids: set[int] = set()
    qthread_ids: set[int] = set()
    running_qthread_ids: set[int] = set()

    for root in roots:
        for obj in _iter_qobjects(root):
            if isinstance(obj, QWidget):
                widget_ids.add(id(obj))
            if isinstance(obj, QTimer):
                timer_ids.add(id(obj))
                try:
                    if obj.isActive():
                        active_timer_ids.add(id(obj))
                except RuntimeError:
                    pass
            if isinstance(obj, QThread):
                qthread_ids.add(id(obj))
                if _is_thread_running(obj):
                    running_qthread_ids.add(id(obj))

    tray_count = 0
    video_thread_running = False
    startup_thread_running = False
    control_scan_threads = 0
    for widget in top_levels:
        tray = getattr(widget, "_tray", None)
        if tray is not None and getattr(tray, "_tray", None) is not None:
            tray_count += 1

        video_thread = getattr(widget, "_video_thread", None)
        if video_thread is not None:
            qthread_ids.add(id(video_thread))
            if _is_thread_running(video_thread):
                running_qthread_ids.add(id(video_thread))
                video_thread_running = True

        startup_thread = getattr(widget, "_startup_health_thread", None)
        if startup_thread is not None:
            qthread_ids.add(id(startup_thread))
            if _is_thread_running(startup_thread):
                running_qthread_ids.add(id(startup_thread))
                startup_thread_running = True

        control_bar = getattr(widget, "control_bar", None)
        for attr in ("_cam_scan_thread", "_model_scan_thread"):
            thread_obj = getattr(control_bar, attr, None)
            if thread_obj is not None:
                qthread_ids.add(id(thread_obj))
                if _is_thread_running(thread_obj):
                    running_qthread_ids.add(id(thread_obj))
                    control_scan_threads += 1

    python_thread_count = len(threading.enumerate())
    uptime_s = max(time.time() - float(app_started_at or time.time()), 0.0)
    fps_value = float(fps or 0.0)

    if memory_mb > thresholds.memory_warning_mb:
        warnings.append(f"GUI 当前内存占用 {memory_mb:.0f} MB，建议观察是否存在持续增长。")
        suggestions.append("如果内存持续上升，请优先检查视频流、截图缓存、后台线程和未释放的页面。")
    if cpu_percent > thresholds.cpu_warning_pct:
        warnings.append(f"CPU 占用约 {cpu_percent:.0f}%，建议避开高负载时段训练或验证。")
        suggestions.append("可把训练/验证任务放入资源排队中心，等待资源恢复后再执行。")
    if fps_value and fps_value < thresholds.fps_warning_threshold:
        warnings.append(f"当前 FPS 约 {fps_value:.1f}，建议检查摄像头、模型大小或推理设备。")
        suggestions.append("可按摄像头启用轻量模型、降低分辨率或临时提升告警阈值。")
    if len(active_timer_ids) > thresholds.active_timer_warning_count:
        warnings.append(f"当前活跃 QTimer 数量为 {len(active_timer_ids)}，建议检查是否存在重复启动的轮询。")
        suggestions.append("关闭不需要的页面后再次采样，确认定时器数量是否下降。")
    if len(running_qthread_ids) > thresholds.running_qthread_warning_count:
        warnings.append(f"当前运行中的 QThread 数量为 {len(running_qthread_ids)}，建议检查后台任务是否及时结束。")
        suggestions.append("优先检查训练、模型导入、摄像头扫描和健康检查线程的关闭逻辑。")
    if tray_count > thresholds.tray_warning_count:
        warnings.append(f"检测到 {tray_count} 个系统托盘管理器，可能存在窗口关闭后资源未释放。")
        suggestions.append("建议关闭并重启 GUI，若仍重复出现请检查 MainWindow.closeEvent。")
    if not suggestions:
        suggestions.append("暂无需要处理的运行守护建议，请保持定期采样和日报归档。")

    return RuntimeGuardSnapshot(
        checked_at=checked_at,
        uptime_s=uptime_s,
        memory_mb=round(memory_mb, 2),
        cpu_percent=round(cpu_percent, 1),
        gpu_summary=gpu_summary,
        **runtime_state,
        fps=round(fps_value, 2),
        top_level_windows=len(top_levels),
        qt_widget_count=len(widget_ids),
        qtimer_count=len(timer_ids),
        active_qtimer_count=len(active_timer_ids),
        qthread_count=len(qthread_ids),
        running_qthread_count=len(running_qthread_ids),
        python_thread_count=python_thread_count,
        tray_count=tray_count,
        video_thread_running=video_thread_running,
        startup_thread_running=startup_thread_running,
        control_scan_threads=control_scan_threads,
        warnings=warnings,
        suggestions=suggestions,
    )


def build_runtime_guard_snapshot_text(snapshot: RuntimeGuardSnapshot) -> str:
    """构建中文运行守护详情。"""
    lines = [
        "长期运行守护快照",
        "",
        f"采样时间：{snapshot.checked_at}",
        f"GUI 运行时长：{format_duration(snapshot.uptime_s)}",
        f"内存占用：{snapshot.memory_mb:.1f} MB",
        f"CPU 占用：{snapshot.cpu_percent:.1f}%",
        f"GPU 状态：{snapshot.gpu_summary}",
        f"硬件温控：{snapshot.thermal_state}（{'运行中' if snapshot.hardware_watchdog_running else '未运行'}）",
        f"推理内存保护：{'分辨率降级' if snapshot.inference_degraded else '黄线保护' if snapshot.inference_memory_alert_active else '正常'}",
        f"压力周期：{snapshot.inference_pressure_episode_id or '-'}，缓存清理 {snapshot.inference_cleanup_count}/{snapshot.inference_cleanup_attempt_count} 次成功",
        f"实时 FPS：{snapshot.fps:.1f}",
        f"顶层窗口：{snapshot.top_level_windows} 个",
        f"Qt 控件：{snapshot.qt_widget_count} 个",
        f"QTimer：{snapshot.active_qtimer_count}/{snapshot.qtimer_count} 个活跃",
        f"QThread：{snapshot.running_qthread_count}/{snapshot.qthread_count} 个运行中",
        f"Python 线程：{snapshot.python_thread_count} 个",
        f"系统托盘管理器：{snapshot.tray_count} 个",
        f"推理线程：{'运行中' if snapshot.video_thread_running else '未运行'}",
        f"启动自检线程：{'运行中' if snapshot.startup_thread_running else '未运行'}",
        f"控制栏扫描线程：{snapshot.control_scan_threads} 个运行中",
        "",
        "风险提醒：",
    ]
    lines.extend(f"- {item}" for item in (snapshot.warnings or ["暂未发现明显运行风险。"]))
    lines.extend(["", "中文修复建议："])
    lines.extend(f"- {item}" for item in snapshot.suggestions)
    return "\n".join(lines)


__all__ = [
    "RuntimeGuardThresholds",
    "RuntimeGuardSnapshot",
    "build_runtime_guard_snapshot_text",
    "collect_runtime_guard_snapshot",
    "format_duration",
]
