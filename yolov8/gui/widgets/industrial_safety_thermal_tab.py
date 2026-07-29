"""Thermal watchdog tab for industrial safety."""

from __future__ import annotations

import logging

from PySide6.QtCore import Q_ARG, QMetaObject, Qt, QTimer
from PySide6.QtWidgets import (
    QFormLayout,
    QGroupBox,
    QLabel,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.industrial_safety_common import (
    _ACCENT,
    _ERROR,
    _INDIGO,
    _NEUTRAL,
    _ROSE,
    _SUCCESS,
    _WARN,
    _apply_input,
    _btn,
    _dspin,
    _set_status_role,
    _stat_label,
    _style_group,
    _style_log,
    _style_splitter,
    _ts,
)
from yolov8.gui.widgets.responsive_layout import (
    ResponsiveFlowLayout,
    ResponsiveSplitter,
)


logger = logging.getLogger(__name__)


class _ThermalWatchdogTab(QWidget):
    """热管控看门狗配置与监控界面。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._watchdog = None
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh_status)
        self._setup_ui()
        self._timer.start(2000)  # 每 2 秒刷新一次状态

    def _setup_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(10)

        # ── 顶部：实时温度仪表盘 ──────────────────────────────────────────────
        dash_box = QGroupBox("实时温度仪表盘")
        _style_group(dash_box)
        dh = ResponsiveFlowLayout(dash_box, horizontal_spacing=12, vertical_spacing=8)

        self._gpu_temp_lbl = _stat_label("GPU 温度", "--", "°C", _ACCENT)
        self._cpu_temp_lbl = _stat_label("CPU 温度", "--", "°C", _SUCCESS)
        self._state_lbl = _stat_label("热状态", "正常", "", _SUCCESS)
        self._fps_limit_lbl = _stat_label("FPS 限速", "--", "fps", _WARN)
        self._model_hint_lbl = _stat_label("模型建议", "full", "", _INDIGO)

        for w in [
            self._gpu_temp_lbl,
            self._cpu_temp_lbl,
            self._state_lbl,
            self._fps_limit_lbl,
            self._model_hint_lbl,
        ]:
            dh.addWidget(w)
        root.addWidget(dash_box)

        # ── 左右分栏 ────────────────────────────────────────────────────────
        splitter = ResponsiveSplitter()
        _style_splitter(splitter)

        # ── 阈值配置面板 ─────────────────────────────────────────────────────
        cfg_box = QGroupBox("温度阈值配置")
        _style_group(cfg_box)
        cf = QFormLayout(cfg_box)
        cf.setSpacing(8)

        self._temp_yellow = _dspin(50, 100, 75, "°C  → 中速降帧")
        self._temp_red = _dspin(60, 110, 83, "°C  → 低速降帧 + 切换轻量模型")
        self._temp_crit = _dspin(70, 120, 90, "°C  → 最低帧率保活")
        self._temp_cool = _dspin(40, 90, 68, "°C  → 恢复全速的回滞温度")

        self._fps_full = _dspin(1, 120, 30, " fps（正常全速）")
        self._fps_mid = _dspin(1, 60, 15, " fps（黄色区）")
        self._fps_low = _dspin(1, 30, 6, " fps（红色区）")
        self._fps_minimal = _dspin(1, 10, 2, " fps（临界保活）")

        self._poll_sec = _dspin(1, 60, 5, " 秒（采样间隔）")
        self._hyst_count = QSpinBox()
        self._hyst_count.setRange(1, 10)
        self._hyst_count.setValue(2)
        _apply_input(self._hyst_count)

        cf.addRow("黄色警戒线:", self._temp_yellow)
        cf.addRow("红色危险线:", self._temp_red)
        cf.addRow("临界紧急线:", self._temp_crit)
        cf.addRow("恢复全速温度:", self._temp_cool)
        cf.addRow("", QLabel(""))
        cf.addRow("FPS 全速:", self._fps_full)
        cf.addRow("FPS 中速:", self._fps_mid)
        cf.addRow("FPS 低速:", self._fps_low)
        cf.addRow("FPS 保活:", self._fps_minimal)
        cf.addRow("", QLabel(""))
        cf.addRow("采样间隔:", self._poll_sec)
        cf.addRow("防抖次数:", self._hyst_count)

        btn_row = ResponsiveFlowLayout()
        self._wd_enable_btn = _btn("启动看门狗", _SUCCESS)
        self._wd_stop_btn = _btn("停止", _ERROR)
        self._wd_save_btn = _btn("保存配置", _INDIGO)
        self._wd_enable_btn.clicked.connect(self._on_start)
        self._wd_stop_btn.clicked.connect(self._on_stop)
        self._wd_save_btn.clicked.connect(self._on_save)
        btn_row.addWidget(self._wd_enable_btn)
        btn_row.addWidget(self._wd_stop_btn)
        btn_row.addWidget(self._wd_save_btn)

        cfg_vbox = QVBoxLayout()
        cfg_vbox.addWidget(cfg_box, 1)
        cfg_vbox.addLayout(btn_row)
        cfg_wrap = QWidget()
        cfg_wrap.setLayout(cfg_vbox)
        splitter.addWidget(cfg_wrap)

        # ── 状态日志 ─────────────────────────────────────────────────────────
        log_box = QGroupBox("热管控事件日志")
        _style_group(log_box)
        ll = QVBoxLayout(log_box)
        self._wd_log = QTextEdit()
        self._wd_log.setReadOnly(True)
        _style_log(self._wd_log)
        clear_btn = _btn("清空日志", _NEUTRAL)
        clear_btn.clicked.connect(self._wd_log.clear)
        ll.addWidget(self._wd_log, 1)
        ll.addWidget(clear_btn)
        splitter.addWidget(log_box)

        splitter.setSizes([480, 560])
        root.addWidget(splitter, 1)

    # ── 槽函数 ────────────────────────────────────────────────────────────────

    def _on_start(self):
        try:
            from yolov8.core.hardware_watchdog import HardwareWatchdog, WatchdogConfig

            cfg = WatchdogConfig(
                temp_yellow=self._temp_yellow.value(),
                temp_red=self._temp_red.value(),
                temp_critical=self._temp_crit.value(),
                temp_cool=self._temp_cool.value(),
                fps_full=self._fps_full.value(),
                fps_mid=self._fps_mid.value(),
                fps_low=self._fps_low.value(),
                fps_minimal=self._fps_minimal.value(),
                poll_interval_sec=self._poll_sec.value(),
                hysteresis_count=self._hyst_count.value(),
            )
            self._watchdog = HardwareWatchdog.__new__(HardwareWatchdog)
            HardwareWatchdog.__init__(self._watchdog)
            # 注入自定义配置
            self._watchdog._config = cfg
            self._watchdog.on_state_change(self._on_state_change)
            self._watchdog.start()
            self._log("[OK] 热管控看门狗已启动")
        except Exception as e:
            self._log(f"[ERROR] 启动失败: {e}")

    def _on_stop(self):
        if self._watchdog:
            self._watchdog.stop()
            self._watchdog = None
            self._log("[STOP] 热管控看门狗已停止")

    def _on_save(self):
        try:
            from yolov8.utils.common.env_config import ConfigManager

            cfg = ConfigManager()
            mapping = {
                "hardware_watchdog.temp_yellow": self._temp_yellow.value(),
                "hardware_watchdog.temp_red": self._temp_red.value(),
                "hardware_watchdog.temp_critical": self._temp_crit.value(),
                "hardware_watchdog.temp_cool": self._temp_cool.value(),
                "hardware_watchdog.fps_full": self._fps_full.value(),
                "hardware_watchdog.fps_mid": self._fps_mid.value(),
                "hardware_watchdog.fps_low": self._fps_low.value(),
                "hardware_watchdog.fps_minimal": self._fps_minimal.value(),
                "hardware_watchdog.poll_interval_sec": self._poll_sec.value(),
                "hardware_watchdog.hysteresis_count": self._hyst_count.value(),
            }
            for k, v in mapping.items():
                cfg.set(k, v)
            cfg.save()
            self._log("[OK] 配置已保存到 config.yaml")
        except Exception as e:
            self._log(f"[WARN] 保存失败: {e}")

    def _on_state_change(self, status):
        state_label = {
            "normal": "正常",
            "yellow": "黄色警告",
            "red": "红色危险",
            "critical": "临界紧急",
        }.get(status.state.value, "?")
        msg = (
            f"[{_ts()}] 热状态变更 -> {state_label} | "
            f"GPU={status.gpu_temp}°C | "
            f"FPS限速={status.fps_limit} | 模型={status.model_hint.value}"
        )
        QMetaObject.invokeMethod(
            self._wd_log,
            "append",
            Qt.ConnectionType.QueuedConnection,
            Q_ARG(str, msg),
        )

    def _refresh_status(self):
        if not self._watchdog:
            return
        try:
            status = self._watchdog.get_status()
            state_colors = {
                "normal": _SUCCESS,
                "yellow": _WARN,
                "red": _ERROR,
                "critical": _ROSE,
            }
            role = state_colors.get(status.state.value, _NEUTRAL)

            if status.gpu_temp is not None:
                gpu_value = self._gpu_temp_lbl.findChild(QLabel, "value")
                gpu_value.setText(f"{status.gpu_temp:.1f}")
                _set_status_role(gpu_value, role)

            self._fps_limit_lbl.findChild(QLabel, "value").setText(
                f"{status.fps_limit:.0f}"
            )
            self._model_hint_lbl.findChild(QLabel, "value").setText(
                status.model_hint.value
            )
            state_value = self._state_lbl.findChild(QLabel, "value")
            state_value.setText(status.state.value.upper())
            _set_status_role(state_value, role)
        except Exception as exc:
            logger.debug("Unable to refresh thermal watchdog state label: %s", exc)

    def _log(self, msg: str):
        self._wd_log.append(f"[{_ts()}] {msg}")


__all__ = ["_ThermalWatchdogTab"]
