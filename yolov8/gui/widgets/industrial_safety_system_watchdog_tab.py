# -*- coding: utf-8 -*-
"""System watchdog and online calibration tab for industrial safety."""

from __future__ import annotations

import logging
import urllib.error
import urllib.request

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QMessageBox,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.utils.common.http_utils import build_http_request, open_http_url
from yolov8.gui.widgets.industrial_safety_common import (
    _ACCENT,
    _INDIGO,
    _NEUTRAL,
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
from yolov8.utils.system.runtime_defaults import (
    resolve_api_health_url,
    resolve_watchdog_health_url,
)


logger = logging.getLogger(__name__)


class _SystemWatchdogTab(QWidget):
    """边缘容灾看门狗与相机在线自校准控制界面。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh_status)
        self._setup_ui()
        self._load_settings()
        self._timer.start(2000)  # 每2秒刷新一次状态

    def _setup_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(10)

        # ── 顶部：实时监测仪表盘 ──────────────────────────────────────────────
        dash_box = QGroupBox("容灾自愈与相机外参实时监测")
        _style_group(dash_box)
        dh = ResponsiveFlowLayout(dash_box, horizontal_spacing=12, vertical_spacing=8)

        self._stat_wd = _stat_label("看门狗守护状态", "已禁用", "", _NEUTRAL)
        self._stat_cal = _stat_label("在线外参自校准", "静默中", "", _NEUTRAL)
        self._stat_params = _stat_label(
            "当前相机外参 (Pitch/Height)", "--", "", _ACCENT
        )

        for w in [self._stat_wd, self._stat_cal, self._stat_params]:
            dh.addWidget(w)
        root.addWidget(dash_box)

        # ── 左右分栏 ────────────────────────────────────────────────────────
        splitter = ResponsiveSplitter()
        _style_splitter(splitter)

        # ── 左侧：配置面板 ───────────────────────────────────────────────────
        cfg_scroll = QWidget()
        cfg_layout = QVBoxLayout(cfg_scroll)
        cfg_layout.setContentsMargins(0, 0, 0, 0)
        cfg_layout.setSpacing(10)

        # 1. 看门狗配置 Box
        wd_box = QGroupBox("容灾看门狗守护配置")
        _style_group(wd_box)
        wd_form = QFormLayout(wd_box)
        wd_form.setSpacing(8)

        self._wd_enabled = QCheckBox("启用看门狗进程级守护")

        self._wd_interval = _dspin(1.0, 300.0, 10.0, " 秒（检查周期）")
        self._wd_url = QLineEdit()
        self._wd_url.setPlaceholderText("留空则跟随 api.host/api.port")
        _apply_input(self._wd_url)

        self._wd_max_failures = QSpinBox()
        self._wd_max_failures.setRange(1, 10)
        self._wd_max_failures.setValue(3)
        self._wd_max_failures.setSuffix(" 次（允许最大连续失败次数）")
        _apply_input(self._wd_max_failures)

        self._wd_timeout = _dspin(0.5, 30.0, 5.0, " 秒（请求超时时间）")

        self._wd_restart_cmd = QLineEdit()
        self._wd_restart_cmd.setPlaceholderText("留空则使用默认主解析器拉起")
        _apply_input(self._wd_restart_cmd)

        wd_form.addRow("看门狗开关:", self._wd_enabled)
        wd_form.addRow("检测周期:", self._wd_interval)
        wd_form.addRow("健康检查 URL:", self._wd_url)
        wd_form.addRow("最大失败门限:", self._wd_max_failures)
        wd_form.addRow("健康检查超时:", self._wd_timeout)
        wd_form.addRow("自定义重启命令:", self._wd_restart_cmd)

        cfg_layout.addWidget(wd_box)

        # 2. 相机在线校准 Box
        cal_box = QGroupBox("相机在线自校准算子配置")
        _style_group(cal_box)
        cal_form = QFormLayout(cal_box)
        cal_form.setSpacing(8)

        self._cal_enabled = QCheckBox("启用相机在线自校准算子")

        self._cal_interval = QSpinBox()
        self._cal_interval.setRange(10, 10000)
        self._cal_interval.setValue(100)
        self._cal_interval.setSuffix(" 帧（拟合校准的评估周期）")
        _apply_input(self._cal_interval)

        self._cal_min_depth = _dspin(0.1, 5.0, 0.5, " 米（拟合最小深度限制）")
        self._cal_max_depth = _dspin(2.0, 50.0, 10.0, " 米（拟合最大深度限制）")
        self._cal_smoothing = _dspin(0.01, 1.0, 0.1, " （EMA 滤波更新平滑系数）")

        cal_form.addRow("自校准开关:", self._cal_enabled)
        cal_form.addRow("自校准评估周期:", self._cal_interval)
        cal_form.addRow("最小拟合深度:", self._cal_min_depth)
        cal_form.addRow("最大拟合深度:", self._cal_max_depth)
        cal_form.addRow("外参平滑系数:", self._cal_smoothing)

        cfg_layout.addWidget(cal_box)

        # 动作按钮
        btn_layout = ResponsiveFlowLayout()
        self._btn_save = _btn("保存系统配置", _INDIGO)
        self._btn_test_url = _btn("诊断健康 URL", _ACCENT)
        self._btn_reset_cam = _btn("重置相机外参", _WARN)

        self._btn_save.clicked.connect(self._on_save)
        self._btn_test_url.clicked.connect(self._on_test_url)
        self._btn_reset_cam.clicked.connect(self._on_reset_cam)

        btn_layout.addWidget(self._btn_save)
        btn_layout.addWidget(self._btn_test_url)
        btn_layout.addWidget(self._btn_reset_cam)
        cfg_layout.addLayout(btn_layout)

        splitter.addWidget(cfg_scroll)

        # ── 右侧：日志与事件输出 ─────────────────────────────────────────────
        log_box = QGroupBox("容灾守护与外参校准系统日志")
        _style_group(log_box)
        ll = QVBoxLayout(log_box)

        self._log_edit = QTextEdit()
        self._log_edit.setReadOnly(True)
        _style_log(self._log_edit)

        clear_btn = _btn("清空日志", _NEUTRAL)
        clear_btn.clicked.connect(self._log_edit.clear)

        ll.addWidget(self._log_edit, 1)
        ll.addWidget(clear_btn)

        splitter.addWidget(log_box)
        splitter.setSizes([520, 520])

        root.addWidget(splitter, 1)

    def _load_settings(self):
        try:
            from yolov8.utils.common.env_config import get_config_manager

            cm = get_config_manager()
            self._wd_enabled.setChecked(bool(cm.get("watchdog.enabled", False)))
            self._wd_interval.setValue(
                float(cm.get("watchdog.check_interval_sec", 10.0))
            )
            self._wd_url.setText(resolve_watchdog_health_url(cm))
            self._wd_max_failures.setValue(int(cm.get("watchdog.max_failures", 3)))
            self._wd_timeout.setValue(float(cm.get("watchdog.timeout_sec", 5.0)))
            self._wd_restart_cmd.setText(str(cm.get("watchdog.restart_command", "")))

            self._cal_enabled.setChecked(
                bool(cm.get("online_calibration.enabled", False))
            )
            self._cal_interval.setValue(
                int(cm.get("online_calibration.calibration_interval_frames", 100))
            )
            self._cal_min_depth.setValue(
                float(cm.get("online_calibration.min_depth_m", 0.5))
            )
            self._cal_max_depth.setValue(
                float(cm.get("online_calibration.max_depth_m", 10.0))
            )
            self._cal_smoothing.setValue(
                float(cm.get("online_calibration.smoothing_alpha", 0.1))
            )

            self._log("[OK] 配置数据已成功载入")
        except Exception as e:
            self._log(f"[ERROR] 载入配置数据失败: {e}")

    def _on_save(self):
        try:
            from yolov8.utils.common.env_config import get_config_manager

            cm = get_config_manager()
            cm.set("watchdog.enabled", self._wd_enabled.isChecked())
            cm.set("watchdog.check_interval_sec", self._wd_interval.value())
            health_url = self._wd_url.text().strip()
            cm.set(
                "watchdog.health_url",
                "" if health_url == resolve_api_health_url(cm) else health_url,
            )
            cm.set("watchdog.max_failures", self._wd_max_failures.value())
            cm.set("watchdog.timeout_sec", self._wd_timeout.value())
            cm.set("watchdog.restart_command", self._wd_restart_cmd.text())

            cm.set("online_calibration.enabled", self._cal_enabled.isChecked())
            cm.set(
                "online_calibration.calibration_interval_frames",
                self._cal_interval.value(),
            )
            cm.set("online_calibration.min_depth_m", self._cal_min_depth.value())
            cm.set("online_calibration.max_depth_m", self._cal_max_depth.value())
            cm.set("online_calibration.smoothing_alpha", self._cal_smoothing.value())
            cm.save()

            self._log("[OK] 全局配置已成功保存到 config.yaml")
            QMessageBox.information(
                self,
                "保存成功",
                "系统配置已保存成功！看门狗的配置修改在下一次启动 API 时生效。",
            )
        except Exception as e:
            self._log(f"[ERROR] 保存配置失败: {e}")
            QMessageBox.critical(self, "错误", f"保存配置失败: {e}")

    def _on_test_url(self):
        url = self._wd_url.text().strip()
        if not url:
            self._log("[ERROR] 诊断失败: 检查 URL 不能为空")
            return

        self._log(f"[RUN] 开始对健康 URL [{url}] 进行瞬时连接测试...")
        try:
            req = build_http_request(url, method="GET")
            req.add_header("User-Agent", "YOLOv8-Watchdog-Diag/1.0")
            with open_http_url(
                req, timeout=self._wd_timeout.value()
            ) as response:
                status = response.status
                self._log(f"[OK] 诊断成功! HTTP Response Code: {status}")
        except urllib.error.HTTPError as he:
            self._log(f"[ERROR] 诊断失败! HTTP 异常状态码: {he.code}")
        except urllib.error.URLError as ue:
            self._log(f"[ERROR] 诊断失败! 网络连接异常: {ue.reason}")
        except Exception as e:
            self._log(f"[ERROR] 诊断失败! 捕获到未知异常: {e}")

    def _on_reset_cam(self):
        try:
            from yolov8.utils.common.env_config import get_config_manager

            cm = get_config_manager()
            # 假定将相机外参自校准覆盖的临时值重置为 config.yaml 的默认定义
            cm.set("vision.camera.pitch_degrees", 10.0)
            cm.set("vision.camera.height_m", 1.0)
            cm.save()
            self._log("[RESET] 相机初始物理外参已成功重置 (Pitch: 10.0°, Height: 1.0m)")
        except Exception as e:
            self._log(f"[ERROR] 重置外参失败: {e}")

    def _refresh_status(self):
        try:
            from yolov8.utils.common.env_config import get_config_manager

            cm = get_config_manager()

            wd_on = bool(cm.get("watchdog.enabled", False))
            cal_on = bool(cm.get("online_calibration.enabled", False))

            # 更新看门狗标签
            wd_value = self._stat_wd.findChild(QLabel, "value")
            wd_value.setText("已启用" if wd_on else "已禁用")
            _set_status_role(wd_value, _SUCCESS if wd_on else _NEUTRAL)

            # 更新在线自校准标签
            cal_value = self._stat_cal.findChild(QLabel, "value")
            cal_value.setText("活动中" if cal_on else "静默中")
            _set_status_role(cal_value, _SUCCESS if cal_on else _NEUTRAL)

            # 更新当前相机参数标签
            pitch = float(cm.get("vision.camera.pitch_degrees", 10.0))
            height = float(cm.get("vision.camera.height_m", 1.0))
            params_value = self._stat_params.findChild(QLabel, "value")
            params_value.setText(f"{pitch:.1f}° / {height:.2f}m")
            _set_status_role(params_value, _ACCENT)
        except Exception as exc:
            logger.debug("Unable to refresh watchdog parameter label: %s", exc)

    def _log(self, msg: str):
        self._log_edit.append(f"[{_ts()}] {msg}")


__all__ = ["_SystemWatchdogTab"]
