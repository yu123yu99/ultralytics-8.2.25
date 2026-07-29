"""Digital twin streaming tab for industrial safety."""

from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.core.protocol_runtime_config import twin_streamer_defaults
from yolov8.gui.widgets.industrial_safety_common import (
    _ACCENT,
    _ERROR,
    _INDIGO,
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


class _TwinStreamerTab(QWidget):
    """3D 数字孪生 WebSocket 推流配置界面。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._streamer = None
        self._status_timer = QTimer(self)
        self._status_timer.timeout.connect(self._refresh_status)
        self._status_timer.start(3000)
        self._setup_ui()

    def _setup_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(10)

        # ── 顶部状态栏 ────────────────────────────────────────────────────────
        status_box = QGroupBox("WebSocket 推流状态")
        _style_group(status_box)
        sh = ResponsiveFlowLayout(status_box, horizontal_spacing=12, vertical_spacing=8)

        self._ws_status_lbl = _stat_label("推流状态", "已停止", "", _ERROR)
        self._ws_client_lbl = _stat_label("客户端数", "0", "个", _ACCENT)
        self._ws_frame_lbl = _stat_label("已推帧数", "0", "帧", _SUCCESS)
        self._ws_fps_lbl = _stat_label("推流 FPS", "--", "fps", _WARN)

        for w in [
            self._ws_status_lbl,
            self._ws_client_lbl,
            self._ws_frame_lbl,
            self._ws_fps_lbl,
        ]:
            sh.addWidget(w)
        root.addWidget(status_box)

        splitter = ResponsiveSplitter()
        _style_splitter(splitter)

        # ── 推流器配置面板 ────────────────────────────────────────────────────
        cfg_box = QGroupBox("推流器配置")
        _style_group(cfg_box)
        cf = QFormLayout(cfg_box)
        cf.setSpacing(8)

        stream_defaults = twin_streamer_defaults()
        self._ws_host = QLineEdit(str(stream_defaults.get("host") or ""))
        _apply_input(self._ws_host)
        self._ws_port = QSpinBox()
        self._ws_port.setRange(1024, 65535)
        self._ws_port.setValue(
            int(stream_defaults.get("port") or self._ws_port.minimum())
        )
        _apply_input(self._ws_port)
        self._ws_fps = _dspin(
            1, 60, float(stream_defaults.get("max_fps") or 1), " fps（推流最大帧率）"
        )
        self._ws_maxcli = QSpinBox()
        self._ws_maxcli.setRange(1, 64)
        self._ws_maxcli.setValue(
            int(stream_defaults.get("max_clients") or self._ws_maxcli.minimum())
        )
        _apply_input(self._ws_maxcli)
        self._ws_compress_cb = QCheckBox("启用 JSON 压缩（多路大屏节省带宽）")
        self._ws_compress_cb.setChecked(bool(stream_defaults.get("compress")))

        cf.addRow("监听地址:", self._ws_host)
        cf.addRow("端口:", self._ws_port)
        cf.addRow("最大 FPS:", self._ws_fps)
        cf.addRow("最大客户端:", self._ws_maxcli)
        cf.addRow("", self._ws_compress_cb)

        btn_row = ResponsiveFlowLayout()
        start_btn = _btn("启动推流服务", _SUCCESS)
        stop_btn = _btn("停止", _ERROR)
        save_btn = _btn("保存配置", _INDIGO)
        start_btn.clicked.connect(self._on_start)
        stop_btn.clicked.connect(self._on_stop)
        save_btn.clicked.connect(self._on_save)
        btn_row.addWidget(start_btn)
        btn_row.addWidget(stop_btn)
        btn_row.addWidget(save_btn)

        cfg_vbox = QVBoxLayout()
        cfg_vbox.addWidget(cfg_box, 1)
        cfg_vbox.addLayout(btn_row)
        cfg_wrap = QWidget()
        cfg_wrap.setLayout(cfg_vbox)
        splitter.addWidget(cfg_wrap)

        # ── 摄像头标定参数面板 ────────────────────────────────────────────────
        calib_box = QGroupBox("摄像头标定参数（3D 坐标精度）")
        _style_group(calib_box)
        cal = QFormLayout(calib_box)
        cal.setSpacing(8)

        self._calib_cam_id = QSpinBox()
        _apply_input(self._calib_cam_id)
        self._calib_w = QSpinBox()
        self._calib_w.setRange(1, 7680)
        self._calib_w.setValue(1920)
        _apply_input(self._calib_w)
        self._calib_h = QSpinBox()
        self._calib_h.setRange(1, 4320)
        self._calib_h.setValue(1080)
        _apply_input(self._calib_h)
        self._calib_height_m = _dspin(0.5, 30, 4.0, " 米（摄像头安装高度）")
        self._calib_gw = _dspin(1, 500, 30.0, " 米（地面视野宽度）")
        self._calib_gd = _dspin(1, 500, 20.0, " 米（地面视野深度）")

        cal.addRow("摄像头 ID:", self._calib_cam_id)
        cal.addRow("图像宽度:", self._calib_w)
        cal.addRow("图像高度:", self._calib_h)
        cal.addRow("安装高度:", self._calib_height_m)
        cal.addRow("地面宽度:", self._calib_gw)
        cal.addRow("地面深度:", self._calib_gd)

        hint = QLabel(
            "提示：提供完整标定参数（K/rvec/tvec）时使用透视反投影；\n"
            "   未配置时使用比例估算模式（仍可驱动 3D 引擎）"
        )
        hint.setObjectName("IndustrialSafetyHint")
        hint.setWordWrap(True)

        apply_calib_btn = _btn("应用标定参数", _ACCENT)
        apply_calib_btn.clicked.connect(self._on_apply_calib)

        calib_vbox = QVBoxLayout()
        calib_vbox.addWidget(calib_box)
        calib_vbox.addWidget(hint)
        calib_vbox.addWidget(apply_calib_btn)
        calib_vbox.addStretch()

        calib_log_box = QGroupBox("推流事件日志")
        _style_group(calib_log_box)
        ll = QVBoxLayout(calib_log_box)
        self._ws_log = QTextEdit()
        self._ws_log.setReadOnly(True)
        _style_log(self._ws_log)
        ll.addWidget(self._ws_log)

        right_vbox = QVBoxLayout()
        right_vbox.addLayout(calib_vbox)
        right_vbox.addWidget(calib_log_box, 1)
        right_wrap = QWidget()
        right_wrap.setLayout(right_vbox)
        splitter.addWidget(right_wrap)

        splitter.setSizes([480, 560])
        root.addWidget(splitter, 1)

    def _on_start(self):
        try:
            from yolov8.core.twin_websocket_streamer import (
                TwinWebSocketStreamer,
                StreamerConfig,
            )

            cfg = StreamerConfig(
                host=self._ws_host.text().strip(),
                port=self._ws_port.value(),
                max_fps=self._ws_fps.value(),
                max_clients=self._ws_maxcli.value(),
                compress=self._ws_compress_cb.isChecked(),
            )
            self._streamer = TwinWebSocketStreamer.instance()
            self._streamer._config = cfg
            self._streamer._min_interval = 1.0 / max(cfg.max_fps, 0.1)
            ok = self._streamer.start()
            if ok:
                self._ws_log.append(
                    f"[{_ts()}] [OK] 推流服务已启动 ws://{cfg.host}:{cfg.port}"
                )
                status_value = self._ws_status_lbl.findChild(QLabel, "value")
                status_value.setText("运行中")
                _set_status_role(status_value, _SUCCESS)
            else:
                self._ws_log.append(
                    f"[{_ts()}] [ERROR] 启动失败（请安装 websockets: pip install websockets）"
                )
        except Exception as e:
            self._ws_log.append(f"[{_ts()}] [ERROR] 异常: {e}")

    def _on_stop(self):
        if self._streamer:
            self._streamer.stop()
            self._streamer = None
        self._ws_log.append(f"[{_ts()}] [STOP] 推流服务已停止")
        status_value = self._ws_status_lbl.findChild(QLabel, "value")
        status_value.setText("已停止")
        _set_status_role(status_value, _ERROR)

    def _on_save(self):
        try:
            from yolov8.utils.common.env_config import ConfigManager

            cfg = ConfigManager()
            cfg.set("twin_streamer.host", self._ws_host.text().strip())
            cfg.set("twin_streamer.port", self._ws_port.value())
            cfg.set("twin_streamer.max_fps", self._ws_fps.value())
            cfg.set("twin_streamer.max_clients", self._ws_maxcli.value())
            cfg.set("twin_streamer.compress", self._ws_compress_cb.isChecked())
            cfg.save()
            self._ws_log.append(f"[{_ts()}] [OK] 配置已保存到 config.yaml")
        except Exception as e:
            self._ws_log.append(f"[{_ts()}] [WARN] 保存失败: {e}")

    def _on_apply_calib(self):
        if not self._streamer:
            self._ws_log.append(f"[{_ts()}] [WARN] 请先启动推流服务")
            return
        try:
            from yolov8.core.twin_websocket_streamer import CameraCalibration

            calib = CameraCalibration(
                img_width=self._calib_w.value(),
                img_height=self._calib_h.value(),
                cam_height_m=self._calib_height_m.value(),
                ground_w_m=self._calib_gw.value(),
                ground_d_m=self._calib_gd.value(),
            )
            self._streamer.set_calibration(self._calib_cam_id.value(), calib)
            self._ws_log.append(
                f"[{_ts()}] [OK] 摄像头 {self._calib_cam_id.value()} 标定参数已应用"
            )
        except Exception as e:
            self._ws_log.append(f"[{_ts()}] [ERROR] 应用标定失败: {e}")

    def _refresh_status(self):
        if not self._streamer:
            return
        self._ws_client_lbl.findChild(QLabel, "value").setText(
            str(self._streamer.client_count)
        )
        self._ws_frame_lbl.findChild(QLabel, "value").setText(
            str(self._streamer._frame_id)
        )


__all__ = ["_TwinStreamerTab"]
