#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
硬件监控卡 (HardwareCard)

按配置周期轮询 CPU / 内存 / GPU 占用，并根据配置的分级阈值更新
进度条和告警状态。任意指标进入严重级别时启动告警脉冲，恢复后停止。
"""
from __future__ import annotations

import logging
import time

from PySide6.QtCore    import Qt, QTimer, QPropertyAnimation, QEasingCurve
from PySide6.QtWidgets import (
    QFrame, QVBoxLayout, QHBoxLayout, QLabel, QProgressBar,
    QGraphicsOpacityEffect
)

from yolov8.apps.hardware_watchdog import HardwareWatchdog
from yolov8.core.inference.inference_gateway import InferenceGateway
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.utils.runtime_resource_snapshot import config_float

logger = logging.getLogger(__name__)

try:
    import psutil
    _PSUTIL_OK = True
except ImportError:
    _PSUTIL_OK = False
    logger.warning("HardwareCard: psutil 未安装，CPU/内存数据不可用。")

try:
    import torch
    _TORCH_OK = True
except ImportError:
    _TORCH_OK = False


class HardwareCard(QFrame):
    """GPU / CPU / 内存实时监控卡片（渐变色 + 告警脉冲）。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumHeight(180)
        self._refresh_interval_ms = get_gui_int_default(
            "hardware_card.refresh_interval_ms"
        )
        self._thresholds = (
            get_gui_int_default("hardware_card.safe_threshold_pct"),
            get_gui_int_default("hardware_card.warning_threshold_pct"),
            get_gui_int_default("hardware_card.critical_threshold_pct"),
        )
        if not 0 <= self._thresholds[0] < self._thresholds[1] < self._thresholds[2] <= 100:
            raise ValueError("硬件监控阈值必须在 0-100 内严格递增")
        self._max_displayed_gpus = get_gui_int_default(
            "hardware_card.max_displayed_gpus"
        )
        self._gpu_query_timeout_sec = get_gui_int_default(
            "hardware_card.gpu_query_timeout_sec"
        )
        self._alert_pulse_duration_ms = get_gui_int_default(
            "hardware_card.alert_pulse_duration_ms"
        )
        self._gpu_count  = torch.cuda.device_count() if _TORCH_OK else 0
        self._alerting   = False
        self._alert_anim: QPropertyAnimation | None = None
        self._build_ui()
        self._start_timer()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 12)
        root.setSpacing(8)

        # 标题行 + 告警指示点
        title_row = QHBoxLayout()
        title_row.setSpacing(6)

        title = QLabel("硬件资源监控")
        title.setObjectName("CardTitle")
        title_row.addWidget(title)
        title_row.addStretch()

        self._status_chip = QLabel("监控中")
        self._status_chip.setObjectName("HardwareStatusChip")
        self._status_chip.setProperty("status", "monitoring")
        self._status_chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_row.addWidget(self._status_chip)

        self._alert_dot = QLabel("●")
        self._alert_dot.setObjectName("HardwareAlertDot")
        self._alert_dot.setToolTip("存在高负载告警（指标 ≥ 90%）")
        self._alert_dot.setVisible(False)
        title_row.addWidget(self._alert_dot)

        root.addLayout(title_row)

        # CPU & 内存
        self._cpu_row = self._make_metric_row("CPU占用")
        self._ram_row = self._make_metric_row("内存占用")
        root.addLayout(self._cpu_row[0])
        root.addLayout(self._ram_row[0])

        # GPU（最多显示 2 张）
        self._gpu_rows: list[tuple] = []
        for i in range(min(self._gpu_count, self._max_displayed_gpus)):
            row_data = self._make_metric_row(f"GPU {i} 占用")
            self._gpu_rows.append(row_data)
            root.addLayout(row_data[0])

            vram_data = self._make_metric_row(f"  显存{i}")
            self._gpu_rows.append(vram_data)
            root.addLayout(vram_data[0])

        if self._gpu_count == 0:
            self._gpu_empty_panel = self._make_gpu_empty_panel()
            root.addWidget(self._gpu_empty_panel)
        else:
            self._gpu_ready_hint = QLabel(f"已检测到 {self._gpu_count} 张 CUDA 显卡")
            self._gpu_ready_hint.setObjectName("HardwareGpuReadyHint")
            root.addWidget(self._gpu_ready_hint)

        self._telemetry_meta = QLabel("温控等待推理启动")
        self._telemetry_meta.setObjectName("HardwareTelemetryMeta")
        self._telemetry_meta.setWordWrap(True)
        root.addWidget(self._telemetry_meta)

        root.addStretch()

    def _make_gpu_empty_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("HardwareGpuEmptyPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(4)

        self._gpu_empty_title = QLabel("CUDA 未就绪")
        self._gpu_empty_title.setObjectName("HardwareGpuEmptyTitle")
        self._gpu_empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._gpu_empty_hint = QLabel(
            "当前将使用 CPU 推理；检测到 CUDA 后会自动显示 GPU 与显存"
        )
        self._gpu_empty_hint.setObjectName("HardwareGpuEmptyHint")
        self._gpu_empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._gpu_empty_hint.setWordWrap(True)

        layout.addWidget(self._gpu_empty_title)
        layout.addWidget(self._gpu_empty_hint)
        return panel

    def _make_metric_row(self, label: str) -> tuple:
        """返回 (layout, name_lbl, bar, pct_lbl) 元组。"""
        layout = QHBoxLayout()
        layout.setSpacing(8)

        name_lbl = QLabel(label)
        name_lbl.setObjectName("HardwareMetricName")
        name_lbl.setFixedWidth(60)

        bar = QProgressBar()
        bar.setObjectName("HardwareMetricBar")
        bar.setProperty("severity", "safe")
        bar.setRange(0, 100)
        bar.setValue(0)
        bar.setFixedHeight(6)
        bar.setTextVisible(False)

        pct_lbl = QLabel("0%")
        pct_lbl.setObjectName("HardwareMetricValue")
        pct_lbl.setProperty("severity", "safe")
        pct_lbl.setFixedWidth(36)

        layout.addWidget(name_lbl)
        layout.addWidget(bar, 1)
        layout.addWidget(pct_lbl)

        return layout, name_lbl, bar, pct_lbl

    # ------------------------------------------------------------------
    # GPU 数据采集
    # ------------------------------------------------------------------

    def _get_gpu_util(self, dev_idx: int) -> int:
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(dev_idx)
            return int(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
        except Exception as _e:
            logger.debug("pynvml gpu_util: %s", _e)
        try:
            import subprocess

            from yolov8.utils.common.process_utils import resolve_executable

            nvidia_smi = resolve_executable("nvidia-smi")
            out = subprocess.check_output(  # noqa: S603 - resolved executable
                [nvidia_smi, "--query-gpu=utilization.gpu",
                 "--format=csv,noheader,nounits", f"--id={dev_idx}"],
                timeout=self._gpu_query_timeout_sec,
                stderr=subprocess.DEVNULL,
            ).decode().strip()
            return int(out.split("\n")[0].strip())
        except Exception as _e:
            logger.debug("nvidia-smi gpu_util: %s", _e)
        return 0

    @staticmethod
    def _get_vram_pct(dev_idx: int) -> int:
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(dev_idx)
            info   = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return int(info.used / info.total * 100) if info.total > 0 else 0
        except Exception as _e:
            logger.debug("pynvml vram_pct: %s", _e)
        try:
            if _TORCH_OK:
                free_b, total_b = torch.cuda.mem_get_info(dev_idx)
                used_b = total_b - free_b
                return int(used_b / total_b * 100) if total_b > 0 else 0
        except Exception as _e:
            logger.debug("torch vram_pct: %s", _e)
        return 0

    # ------------------------------------------------------------------
    # 定时刷新
    # ------------------------------------------------------------------

    def _start_timer(self) -> None:
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._timer.start(self._refresh_interval_ms)

    def stop(self) -> None:
        """显式停止轮询定时器（关闭时调用，防止 widget 销毁后仍触发）。"""
        if hasattr(self, "_timer") and self._timer.isActive():
            self._timer.stop()

    def _refresh(self) -> None:
        """每秒轮询一次，更新控件并检测告警状态。"""
        any_critical = False

        if _PSUTIL_OK:
            cpu_pct = int(psutil.cpu_percent(interval=None))
            ram_pct = int(psutil.virtual_memory().percent)
            self._update_row(self._cpu_row, cpu_pct)
            self._update_row(self._ram_row, ram_pct)
            if cpu_pct >= self._thresholds[2] or ram_pct >= self._thresholds[2]:
                any_critical = True

        if _TORCH_OK and self._gpu_count > 0:
            for i, row_data in enumerate(self._gpu_rows):
                dev_idx = i // 2
                if dev_idx >= self._gpu_count:
                    break
                pct = (self._get_gpu_util(dev_idx) if i % 2 == 0
                       else self._get_vram_pct(dev_idx))
                self._update_row(row_data, pct)
                if pct >= self._thresholds[2]:
                    any_critical = True

        runtime_severity, runtime_label = self._refresh_runtime_meta()
        if runtime_severity == "critical":
            any_critical = True
        critical_label = runtime_label if runtime_severity == "critical" else "高负载"

        # 告警脉冲控制
        if any_critical and not self._alerting:
            self._alerting = True
            self._start_alert_pulse(critical_label)
        elif any_critical:
            self._status_chip.setText(critical_label)
        elif not any_critical and self._alerting:
            self._alerting = False
            self._stop_alert_pulse()

        if not any_critical:
            if runtime_severity == "warning":
                self._set_chip_status(runtime_label, "warning")
            else:
                self._set_chip_status("监控中", "monitoring")

    def _refresh_runtime_meta(self) -> tuple[str, str]:
        severity = "normal"
        status_label = ""
        details: list[str] = []
        sampled_now = time.time()
        stale_after_sec = max(
            config_float(None, "runtime_guard.telemetry_stale_after_sec", 15.0),
            0.0,
        )

        watchdog = HardwareWatchdog.get_existing_instance()
        if watchdog is not None:
            status = watchdog.get_status()
            watchdog_running = watchdog.is_running()
            status_age = sampled_now - float(getattr(status, "last_updated", 0.0) or 0.0)
            status_fresh = watchdog_running and status_age <= stale_after_sec
            if status_fresh and status.gpu_temp is not None:
                details.append(f"{status.gpu_temp:.1f}°C")
            if status_fresh and status.gpu_provider != "unavailable":
                scope = "整卡" if status.gpu_memory_scope == "device" else "当前进程"
                details.append(f"{status.gpu_provider} / {scope}")
            details.append("温控运行中" if watchdog_running else "温控未运行")
            if status_fresh and status.state.value in {"red", "critical"}:
                severity, status_label = "critical", "温度危险"
            elif status_fresh and status.state.value == "yellow":
                severity, status_label = "warning", "温度警告"
        else:
            details.append("温控等待推理启动")

        gateway = InferenceGateway.get_existing_instance()
        if gateway is not None:
            pressure = gateway.get_memory_pressure_status()
            pressure_age = sampled_now - float(pressure.get("last_sampled_at") or 0.0)
            pressure_fresh = pressure_age <= stale_after_sec
            if pressure_fresh and pressure.get("degraded") and severity != "critical":
                severity, status_label = "warning", "推理降级"
            elif pressure_fresh and pressure.get("alert_active") and severity == "normal":
                severity, status_label = "warning", "内存压力"
            cleanup_count = int(pressure.get("cleanup_count") or 0)
            attempt_count = int(pressure.get("cleanup_attempt_count") or 0)
            if attempt_count:
                details.append(f"清理 {cleanup_count}/{attempt_count}")

        self._telemetry_meta.setText(" · ".join(details))
        self._telemetry_meta.setToolTip("GPU 温度、指标来源、显存作用域与推理内存保护状态")
        return severity, status_label

    def _update_row(self, row_data: tuple, pct: int) -> None:
        """更新进度条值、动态颜色和文字颜色。"""
        _, _, bar, pct_lbl = row_data
        bar.setValue(pct)
        severity = self._severity_for_pct(pct)
        self._set_style_property(bar, "severity", severity)
        self._set_style_property(pct_lbl, "severity", severity)
        pct_lbl.setText(f"{pct}%")

    def _severity_for_pct(self, pct: int) -> str:
        safe, warning, critical = self._thresholds
        if pct >= critical:
            return "critical"
        if pct >= warning:
            return "warning"
        if pct >= safe:
            return "normal"
        return "safe"

    @staticmethod
    def _set_style_property(widget, name: str, value: str) -> None:
        if widget.property(name) == value:
            return
        widget.setProperty(name, value)
        style = widget.style()
        style.unpolish(widget)
        style.polish(widget)
        widget.update()

    # ------------------------------------------------------------------
    # 告警脉冲
    # ------------------------------------------------------------------

    def _start_alert_pulse(self, label: str = "高负载") -> None:
        """对告警点启动 800ms 正弦脉冲动画。"""
        self._set_chip_status(label, "critical")
        self._alert_dot.setVisible(True)
        effect = QGraphicsOpacityEffect(self._alert_dot)
        self._alert_dot.setGraphicsEffect(effect)
        anim = QPropertyAnimation(effect, b"opacity")
        anim.setDuration(self._alert_pulse_duration_ms)
        anim.setStartValue(0.15)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.Type.SineCurve)
        anim.setLoopCount(-1)
        anim.start()
        self._alert_anim = anim

    def _set_chip_status(self, text: str, status: str) -> None:
        self._status_chip.setText(text)
        self._set_style_property(self._status_chip, "status", status)

    def _stop_alert_pulse(self) -> None:
        """停止告警脉冲并隐藏指示点。"""
        if self._alert_anim:
            self._alert_anim.stop()
            self._alert_anim = None
        self._set_chip_status("监控中", "monitoring")
        self._alert_dot.setGraphicsEffect(None)
        self._alert_dot.setVisible(False)
