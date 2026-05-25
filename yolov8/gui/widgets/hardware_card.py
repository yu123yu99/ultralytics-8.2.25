#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
硬件监控卡 (HardwareCard)

每秒轮询 CPU / 内存 / GPU 占用，动态渐变色进度条：
  < 40%  安全绿   #39FF14
  40-70% 正常青绿 #00E5FF
  70-90% 警告橙   #F59E0B
  > 90%  危险红   #FF4444

任意指标超 90% 时，标题旁的告警指示点产生脉冲动画；
全部恢复后，动画自动停止。
"""
from __future__ import annotations

import logging

from PySide6.QtCore    import Qt, QTimer, QPropertyAnimation, QEasingCurve
from PySide6.QtWidgets import (
    QFrame, QVBoxLayout, QHBoxLayout, QLabel, QProgressBar,
    QGraphicsOpacityEffect
)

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


def _bar_stylesheet(pct: int) -> str:
    """根据占用率返回动态渐变感知进度条 stylesheet。"""
    if pct >= 90:
        color = "#FF4444"
    elif pct >= 70:
        color = "#F59E0B"
    elif pct >= 40:
        color = "#00E5FF"
    else:
        color = "#39FF14"
    return (
        "QProgressBar {"
        "  background: #1F2937; border: none; border-radius: 3px;"
        "}"
        f"QProgressBar::chunk {{"
        f"  background: {color}; border-radius: 3px;"
        "}"
    )


class HardwareCard(QFrame):
    """GPU / CPU / 内存实时监控卡片（渐变色 + 告警脉冲）。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumHeight(180)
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
        self._status_chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_chip.setStyleSheet(
            self._chip_style("#22D3EE", "rgba(8, 145, 178, 0.14)")
        )
        title_row.addWidget(self._status_chip)

        self._alert_dot = QLabel("●")
        self._alert_dot.setStyleSheet(
            "color: #FF4444; font-size: 10px; padding: 0 2px;"
        )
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
        for i in range(min(self._gpu_count, 2)):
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
            self._gpu_ready_hint.setStyleSheet(
                "color: #64748B; font-size: 11px; background: transparent;"
            )
            root.addWidget(self._gpu_ready_hint)

        root.addStretch()

    @staticmethod
    def _chip_style(color: str, background: str) -> str:
        return (
            f"color: {color}; background: {background};"
            "border: 1px solid rgba(148, 163, 184, 0.22);"
            "border-radius: 8px; font-size: 10px; font-weight: 800;"
            "padding: 3px 8px;"
        )

    def _make_gpu_empty_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("HardwareGpuEmptyPanel")
        panel.setStyleSheet(
            """
            QFrame#HardwareGpuEmptyPanel {
                background: rgba(15, 23, 42, 0.58);
                border: 1px solid rgba(75, 85, 99, 0.50);
                border-radius: 8px;
            }
            """
        )
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(4)

        self._gpu_empty_title = QLabel("CUDA 未就绪")
        self._gpu_empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._gpu_empty_title.setStyleSheet(
            "color: #CBD5E1; font-size: 12px; font-weight: 700; "
            "background: transparent; border: none;"
        )

        self._gpu_empty_hint = QLabel(
            "当前将使用 CPU 推理；检测到 CUDA 后会自动显示 GPU 与显存"
        )
        self._gpu_empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._gpu_empty_hint.setWordWrap(True)
        self._gpu_empty_hint.setStyleSheet(
            "color: #64748B; font-size: 11px; "
            "background: transparent; border: none;"
        )

        layout.addWidget(self._gpu_empty_title)
        layout.addWidget(self._gpu_empty_hint)
        return panel

    @staticmethod
    def _make_metric_row(label: str) -> tuple:
        """返回 (layout, name_lbl, bar, pct_lbl) 元组。"""
        layout = QHBoxLayout()
        layout.setSpacing(8)

        name_lbl = QLabel(label)
        name_lbl.setFixedWidth(60)
        name_lbl.setStyleSheet("color: #6B7280; font-size: 11px;")

        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(0)
        bar.setFixedHeight(6)
        bar.setTextVisible(False)
        bar.setStyleSheet(_bar_stylesheet(0))

        pct_lbl = QLabel("0%")
        pct_lbl.setFixedWidth(36)
        pct_lbl.setStyleSheet("color: #9CA3AF; font-size: 11px;")

        layout.addWidget(name_lbl)
        layout.addWidget(bar, 1)
        layout.addWidget(pct_lbl)

        return layout, name_lbl, bar, pct_lbl

    # ------------------------------------------------------------------
    # GPU 数据采集
    # ------------------------------------------------------------------

    @staticmethod
    def _get_gpu_util(dev_idx: int) -> int:
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(dev_idx)
            return int(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
        except Exception as _e:
            logger.debug("pynvml gpu_util: %s", _e)
        try:
            import subprocess
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu",
                 "--format=csv,noheader,nounits", f"--id={dev_idx}"],
                timeout=2, stderr=subprocess.DEVNULL,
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
        self._timer.start(1000)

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
            if cpu_pct >= 90 or ram_pct >= 90:
                any_critical = True

        if _TORCH_OK and self._gpu_count > 0:
            for i, row_data in enumerate(self._gpu_rows):
                dev_idx = i // 2
                if dev_idx >= self._gpu_count:
                    break
                pct = (self._get_gpu_util(dev_idx) if i % 2 == 0
                       else self._get_vram_pct(dev_idx))
                self._update_row(row_data, pct)
                if pct >= 90:
                    any_critical = True

        # 告警脉冲控制
        if any_critical and not self._alerting:
            self._alerting = True
            self._start_alert_pulse()
        elif not any_critical and self._alerting:
            self._alerting = False
            self._stop_alert_pulse()

    @staticmethod
    def _update_row(row_data: tuple, pct: int) -> None:
        """更新进度条值、动态颜色和文字颜色。"""
        _, _, bar, pct_lbl = row_data
        bar.setValue(pct)
        bar.setStyleSheet(_bar_stylesheet(pct))
        if pct >= 90:
            color = "#FF6B6B"
        elif pct >= 70:
            color = "#FBB040"
        else:
            color = "#9CA3AF"
        pct_lbl.setStyleSheet(f"color: {color}; font-size: 11px;")
        pct_lbl.setText(f"{pct}%")

    # ------------------------------------------------------------------
    # 告警脉冲
    # ------------------------------------------------------------------

    def _start_alert_pulse(self) -> None:
        """对告警点启动 800ms 正弦脉冲动画。"""
        self._status_chip.setText("高负载")
        self._status_chip.setStyleSheet(
            self._chip_style("#FF6B6B", "rgba(127, 29, 29, 0.34)")
        )
        self._alert_dot.setVisible(True)
        effect = QGraphicsOpacityEffect(self._alert_dot)
        self._alert_dot.setGraphicsEffect(effect)
        anim = QPropertyAnimation(effect, b"opacity")
        anim.setDuration(800)
        anim.setStartValue(0.15)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.Type.SineCurve)
        anim.setLoopCount(-1)
        anim.start()
        self._alert_anim = anim

    def _stop_alert_pulse(self) -> None:
        """停止告警脉冲并隐藏指示点。"""
        if self._alert_anim:
            self._alert_anim.stop()
            self._alert_anim = None
        self._status_chip.setText("监控中")
        self._status_chip.setStyleSheet(
            self._chip_style("#22D3EE", "rgba(8, 145, 178, 0.14)")
        )
        self._alert_dot.setGraphicsEffect(None)
        self._alert_dot.setVisible(False)
