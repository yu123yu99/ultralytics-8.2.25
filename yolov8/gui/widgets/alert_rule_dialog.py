#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Alert rule editor dialog extracted from AlertRulePage."""

from __future__ import annotations

import logging
import uuid

from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QLineEdit,
    QDoubleSpinBox,
    QSpinBox,
    QCheckBox,
    QDialog,
    QFormLayout,
    QDialogButtonBox,
    QGroupBox,
)

from yolov8.gui.widgets.gui_defaults import (
    get_gui_bool_default,
    get_gui_default,
    get_gui_float_default,
    get_gui_int_default,
)
from yolov8.gui.widgets.control_metrics import apply_action_button_metrics

logger = logging.getLogger(__name__)

# ── 设计令牌 ─────────────────────────────────────────────────────────────────
_BG_PRIMARY = "#0A0E1A"
_BG_CARD = "#0F1629"
_BG_SURFACE = "#131B2E"
_BORDER = "#1A2035"
_CYAN = "#00E5FF"
_TEXT_PRIMARY = "#E2E8F0"
_TEXT_MUTED = "#6B7280"
_TEXT_DIM = "#374151"
_SUCCESS = "#10B981"
_WARN = "#F59E0B"
_ERROR = "#EF4444"
_ORANGE = "#F97316"


# ── 规则编辑对话框 ────────────────────────────────────────────────────────────


class _RuleEditDialog(QDialog):
    """新建/编辑规则的模态对话框。"""

    def __init__(self, rule=None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("编辑报警规则" if rule else "新建报警规则")
        self.setMinimumWidth(480)
        self.setStyleSheet(f"""
            QDialog {{
                background: {_BG_SURFACE};
                color: {_TEXT_PRIMARY};
            }}
            QLabel {{ color: {_TEXT_MUTED}; font-size: 11px; }}
            QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox, QTextEdit {{
                background: {_BG_PRIMARY};
                border: 1px solid {_BORDER};
                border-radius: 5px;
                color: {_TEXT_PRIMARY};
                font-size: 12px;
                padding: 3px 6px;
            }}
            QCheckBox {{ color: {_TEXT_PRIMARY}; font-size: 12px; }}
            QGroupBox {{
                color: {_TEXT_MUTED};
                border: 1px solid {_BORDER};
                border-radius: 6px;
                margin-top: 8px;
                padding: 8px;
                font-size: 10px;
                font-weight: bold;
            }}
        """)
        self._rule = rule
        self._build_ui()
        if rule:
            self._fill(rule)

    def _build_ui(self) -> None:
        from PySide6.QtWidgets import QTabWidget, QScrollArea

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        tabs = QTabWidget()
        tabs.setStyleSheet(f"""
            QTabWidget::pane {{
                border: 1px solid {_BORDER};
                border-radius: 6px;
                background: {_BG_SURFACE};
            }}
            QTabBar::tab {{
                background: {_BG_PRIMARY};
                color: {_TEXT_MUTED};
                border: 1px solid {_BORDER};
                border-radius: 4px;
                padding: 5px 14px;
                margin-right: 2px;
            }}
            QTabBar::tab:selected {{
                background: {_BG_SURFACE};
                color: #00E5FF;
                border-bottom: 2px solid #00E5FF;
            }}
        """)

        # ───── Tab 1: 基本 + 触发条件 + 动作 ────────────────────
        main_tab = QWidget()
        main_lay = QVBoxLayout(main_tab)
        main_lay.setSpacing(8)

        # 基本信息
        basic = QGroupBox("基本信息")
        form = QFormLayout(basic)
        self._name_edit = QLineEdit()
        self._id_edit = QLineEdit()
        self._id_edit.setPlaceholderText("自动生成（留空）")
        self._enabled_cb = QCheckBox("启用此规则")
        self._enabled_cb.setChecked(get_gui_bool_default("alert_rules.enabled"))
        form.addRow("规则名称:", self._name_edit)
        form.addRow("规则 ID:", self._id_edit)
        form.addRow("", self._enabled_cb)
        main_lay.addWidget(basic)

        # 触发条件
        cond = QGroupBox("触发条件")
        cform = QFormLayout(cond)
        self._class_edit = QLineEdit()
        self._class_edit.setPlaceholderText("如 no_helmet，留空=任意类")
        self._min_count = QSpinBox()
        self._min_count.setRange(1, 100)
        self._min_count.setValue(get_gui_int_default("alert_rules.condition_min_count"))
        self._min_conf = QDoubleSpinBox()
        self._min_conf.setRange(0.0, 1.0)
        self._min_conf.setSingleStep(get_gui_float_default("alert_rules.conf_step"))
        self._min_conf.setValue(get_gui_float_default("alert_rules.condition_min_conf"))
        self._cooldown = QDoubleSpinBox()
        self._cooldown.setRange(0, 3600)
        self._cooldown.setSingleStep(
            get_gui_float_default("alert_rules.cooldown_step_sec")
        )
        self._cooldown.setValue(get_gui_float_default("alert_rules.cooldown_sec"))
        cform.addRow("检测类名:", self._class_edit)
        cform.addRow("最少数量:", self._min_count)
        cform.addRow("置信度阈值:", self._min_conf)
        cform.addRow("冷却时间(秒):", self._cooldown)
        main_lay.addWidget(cond)

        # 动作配置
        act = QGroupBox("触发动作")
        aform = QFormLayout(act)
        self._act_log_cb = QCheckBox("写入运行日志")
        self._act_tts_cb = QCheckBox("TTS 语音播报")
        self._act_web_cb = QCheckBox("HTTP Webhook 推送")
        self._act_ser_cb = QCheckBox("串口 PLC 发令")
        self._act_modbus_cb = QCheckBox("Modbus TCP 联动")
        self._act_mqtt_cb = QCheckBox("MQTT 推送")
        self._tts_text = QLineEdit()
        self._tts_text.setPlaceholderText("语音播报文本（留空 = 规则名称）")
        self._webhook_url = QLineEdit()
        self._webhook_url.setPlaceholderText(
            str(get_gui_default("alert_rules.webhook_url_placeholder"))
        )
        self._serial_cmd = QLineEdit()
        self._serial_cmd.setPlaceholderText("HEX 指令（如 FF 01 00）")
        self._modbus_addr = QSpinBox()
        self._modbus_addr.setRange(0, 65535)
        self._modbus_val = QSpinBox()
        self._modbus_val.setRange(0, 65535)
        self._modbus_val.setValue(
            get_gui_int_default("alert_rules.modbus_default_value")
        )
        modbus_h = QHBoxLayout()
        modbus_h.addWidget(QLabel("线圈/寄存器:"))
        modbus_h.addWidget(self._modbus_addr)
        modbus_h.addWidget(QLabel("写入値:"))
        modbus_h.addWidget(self._modbus_val)
        self._mqtt_topic = QLineEdit()
        self._mqtt_topic.setPlaceholderText(
            f"如 {get_gui_default('alert_rules.mqtt_topic')}"
        )
        self._mqtt_payload = QLineEdit()
        self._mqtt_payload.setPlaceholderText("如 {}（自动填入检测事件）")

        aform.addRow("", self._act_log_cb)
        aform.addRow("", self._act_tts_cb)
        aform.addRow("语音文本:", self._tts_text)
        aform.addRow("", self._act_web_cb)
        aform.addRow("Webhook URL:", self._webhook_url)
        aform.addRow("", self._act_ser_cb)
        aform.addRow("串口指令:", self._serial_cmd)
        aform.addRow("", self._act_modbus_cb)
        aform.addRow("Modbus 配置:", modbus_h)
        aform.addRow("", self._act_mqtt_cb)
        aform.addRow("MQTT 主题:", self._mqtt_topic)
        aform.addRow("MQTT 载荷:", self._mqtt_payload)
        self._act_log_cb.setChecked(
            get_gui_bool_default("alert_rules.log_action_enabled")
        )
        main_lay.addWidget(act)

        # 将 Tab1 包裹入滚动区
        scroll1 = QScrollArea()
        scroll1.setWidgetResizable(True)
        scroll1.setWidget(main_tab)
        scroll1.setStyleSheet("QScrollArea { border: none; }")
        tabs.addTab(scroll1, "📋 规则配置")

        # ───── Tab 2: 空间约束 (ROI) ──────────────────────────
        roi_tab = QWidget()
        roi_lay = QVBoxLayout(roi_tab)
        roi_lay.setSpacing(8)
        roi_lay.setContentsMargins(8, 8, 8, 8)

        # 控制栏
        ctrl_row = QHBoxLayout()

        self._roi_mode_grp = []  # 模式按钒组
        for mode, icon, tip in [
            ("polygon", "📍 围栏", "多边形电子围栏（目标中心在内即触发）"),
            ("tripwire", "📏 绊线", "虚拟绊线（目标穿越即触发）"),
            ("mask", "🚫 盲区", "屏蔽区域（内部目标不触发）"),
            ("select", "🖱 选择", "选择已绘ROI，Del 键删除"),
        ]:
            btn = QPushButton(icon)
            btn.setCheckable(True)
            btn.setToolTip(tip)
            apply_action_button_metrics(btn)
            btn.setStyleSheet(
                f"QPushButton {{ background: {_BG_PRIMARY}; border: 1px solid {_BORDER};"
                f" border-radius: 4px; color: {_TEXT_MUTED}; padding: 0 8px; }}"
                f"QPushButton:checked {{ background: rgba(0,229,255,0.15);"
                f" border-color: #00E5FF; color: #00E5FF; }}"
            )
            btn.clicked.connect(lambda checked, m=mode: self._on_roi_mode(m))
            ctrl_row.addWidget(btn)
            self._roi_mode_grp.append((mode, btn))

        ctrl_row.addStretch()

        self._btn_capture = QPushButton("📷 抓取当前帧")
        apply_action_button_metrics(self._btn_capture)
        self._btn_capture.setStyleSheet(
            "QPushButton { background: rgba(16,185,129,0.15);"
            " border: 1px solid #10B981; border-radius: 4px;"
            " color: #10B981; padding: 0 10px; }"
            "QPushButton:hover { background: rgba(16,185,129,0.25); }"
        )
        self._btn_capture.clicked.connect(self._on_capture_frame)
        ctrl_row.addWidget(self._btn_capture)

        btn_clear_roi = QPushButton("🗑 清空全部")
        apply_action_button_metrics(btn_clear_roi)
        btn_clear_roi.setStyleSheet(
            f"QPushButton {{ background: rgba(239,68,68,0.12);"
            f" border: 1px solid {_ERROR}; border-radius: 4px;"
            f" color: {_ERROR}; padding: 0 10px; }}"
            f"QPushButton:hover {{ background: rgba(239,68,68,0.22); }}"
        )
        btn_clear_roi.clicked.connect(self._on_clear_roi)
        ctrl_row.addWidget(btn_clear_roi)
        roi_lay.addLayout(ctrl_row)

        # ROI 画布
        from yolov8.gui.widgets.roi_canvas import ROICanvas

        self._roi_canvas = ROICanvas()
        self._roi_canvas.setMinimumHeight(340)
        self._roi_canvas.roi_updated.connect(self._on_roi_updated)
        roi_lay.addWidget(self._roi_canvas, 1)

        # 当前 ROI 数据预览
        self._roi_hint = QLabel(
            "提示：左键添加锤点 | 双击完成多边形 | 右键取消当前操作"
        )
        self._roi_hint.setStyleSheet(
            f"color: {_TEXT_MUTED}; font-size: 10px; padding: 2px 4px;"
        )
        roi_lay.addWidget(self._roi_hint)

        tabs.addTab(roi_tab, "📍 空间约束")

        layout.addWidget(tabs)

        # 确定/取消按钒
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        for button in btns.buttons():
            apply_action_button_metrics(button, min_width=80)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

        # 默认选中围栏模式
        self._on_roi_mode("polygon")

    def _on_roi_mode(self, mode: str) -> None:
        for m, btn in self._roi_mode_grp:
            btn.setChecked(m == mode)
        if hasattr(self, "_roi_canvas"):
            self._roi_canvas.set_mode(mode)

    def _on_capture_frame(self) -> None:
        """尝试从 RTSP / 摄像头抓取一帧作为 ROI 背景图。"""
        from PySide6.QtWidgets import QInputDialog

        source_str, ok = QInputDialog.getText(
            self, "视频源", "请输入摄像头 ID（如 0）或 RTSP 链接：", text="0"
        )
        if not ok or not source_str:
            return

        source = source_str.strip()
        if source.isdigit():
            source = int(source)

        try:
            import cv2
            from PySide6.QtGui import QImage

            self._roi_hint.setText("正在连接视频流并抓拍，请稍候...")
            self.repaint()  # 立即刷新UI提示

            cap = cv2.VideoCapture(source)
            # 对于网络流可能需要等待，这里设置一个超时或直接抓取
            ret, frame = cap.read()
            cap.release()

            if ret:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                qi = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
                self._roi_canvas.set_background(QPixmap.fromImage(qi))
                self._roi_hint.setText("抓拍成功，请在上方绘制 ROI 区域。")
            else:
                self._roi_hint.setText("抓拍失败，无法读取该视频源。")
        except Exception as exc:
            logger.debug(f"抓帧失败: {exc}")
            self._roi_hint.setText(f"抓帧失败: {exc}")

    def _on_clear_roi(self) -> None:
        self._roi_canvas.clear_all()

    def _on_roi_updated(self, data: dict) -> None:
        """ROI 数据更新时刷新提示。"""
        parts = []
        if data.get("roi_polygon"):
            parts.append("围栏 ✓")
        if data.get("tripwire"):
            parts.append("绊线 ✓")
        if data.get("mask_zones"):
            parts.append(f"盲区x{len(data['mask_zones'])} ✓")
        hint = "  |  ".join(parts) if parts else "无空间约束（全局匹配）"
        self._roi_hint.setText(hint)

    def _fill(self, rule) -> None:
        self._name_edit.setText(rule.name)
        self._id_edit.setText(rule.id)
        self._enabled_cb.setChecked(rule.enabled)
        self._class_edit.setText(rule.condition.class_name)
        self._min_count.setValue(rule.condition.min_count)
        self._min_conf.setValue(rule.condition.min_conf)
        self._cooldown.setValue(rule.cooldown_sec)
        self._act_log_cb.setChecked("log" in rule.actions)
        self._act_tts_cb.setChecked("tts" in rule.actions)
        self._act_web_cb.setChecked("webhook" in rule.actions)
        self._act_ser_cb.setChecked("serial" in rule.actions)
        self._act_modbus_cb.setChecked(rule.modbus_action is not None)
        self._act_mqtt_cb.setChecked(rule.mqtt_action is not None)
        self._tts_text.setText(rule.tts_text)
        self._webhook_url.setText(rule.webhook_url)
        self._serial_cmd.setText(rule.serial_command)
        if rule.modbus_action:
            self._modbus_addr.setValue(rule.modbus_action.get("address", 0))
            self._modbus_val.setValue(int(rule.modbus_action.get("value", 1)))
        if rule.mqtt_action:
            self._mqtt_topic.setText(rule.mqtt_action.get("topic", ""))
            self._mqtt_payload.setText(rule.mqtt_action.get("payload", ""))
        # 加载 ROI 数据
        roi_data = {
            "roi_polygon": rule.condition.roi_polygon,
            "tripwire": rule.condition.tripwire,
            "mask_zones": rule.condition.mask_zones,
        }
        self._roi_canvas.load_roi_data(roi_data)

    def get_rule(self):
        """返回构造好的 AlertRule 实例，含 ROI 空间约束字段。"""
        from yolov8.core.alert_rule_engine import AlertRule, AlertCondition

        actions = []
        if self._act_log_cb.isChecked():
            actions.append("log")
        if self._act_tts_cb.isChecked():
            actions.append("tts")
        if self._act_web_cb.isChecked():
            actions.append("webhook")
        if self._act_ser_cb.isChecked():
            actions.append("serial")

        rule_id = self._id_edit.text().strip() or f"rule_{uuid.uuid4().hex[:8]}"

        modbus_action = None
        if self._act_modbus_cb.isChecked():
            from yolov8.core.action_trigger import ModbusAction

            modbus_action = ModbusAction(
                address=self._modbus_addr.value(), value=self._modbus_val.value()
            ).to_dict()

        mqtt_action = None
        if self._act_mqtt_cb.isChecked():
            from yolov8.core.action_trigger import MQTTAction

            mqtt_action = MQTTAction(
                topic=self._mqtt_topic.text().strip()
                or str(get_gui_default("alert_rules.mqtt_topic")),
                payload=self._mqtt_payload.text().strip(),
            ).to_dict()

        # 获取 ROI 数据
        roi_data = self._roi_canvas.get_roi_data()

        return AlertRule(
            id=rule_id,
            name=self._name_edit.text().strip() or "未命名规则",
            enabled=self._enabled_cb.isChecked(),
            condition=AlertCondition(
                class_name=self._class_edit.text().strip(),
                min_count=self._min_count.value(),
                min_conf=self._min_conf.value(),
                roi_polygon=roi_data.get("roi_polygon"),
                tripwire=roi_data.get("tripwire"),
                mask_zones=roi_data.get("mask_zones"),
            ),
            actions=actions,
            tts_text=self._tts_text.text().strip(),
            webhook_url=self._webhook_url.text().strip(),
            serial_command=self._serial_cmd.text().strip(),
            modbus_action=modbus_action,
            mqtt_action=mqtt_action,
            cooldown_sec=self._cooldown.value(),
        )


__all__ = ["_RuleEditDialog"]
