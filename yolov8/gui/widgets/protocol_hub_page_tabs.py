#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""工业协议中心标签页装配。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.gui_defaults import (
    get_gui_default,
    get_gui_float_default,
    get_gui_int_default,
)
from yolov8.gui.widgets.protocol_hub_page_helpers import (
    _BG_PRIMARY,
    _BG_SURFACE,
    _BORDER,
    _CYAN,
    _ERROR,
    _INDIGO,
    _ORANGE,
    _SUCCESS,
    _TEXT_MUTED,
    _TEXT_PRIMARY,
    _WARN,
)
from yolov8.gui.widgets.responsive_layout import ResponsiveFlowLayout
from yolov8.core.protocol_runtime_config import mqtt_defaults

def _make_modbus_tab(self) -> QWidget:
    w = QWidget()
    layout = QVBoxLayout(w)
    layout.setContentsMargins(12, 12, 12, 12)
    layout.setSpacing(10)

    # 连接配置
    conn_box = QGroupBox("连接配置")
    conn_box.setStyleSheet(self._group_style())
    cf = ResponsiveFlowLayout(conn_box, horizontal_spacing=10, vertical_spacing=8)
    cf.setContentsMargins(12, 12, 12, 12)
    cf.setSpacing(10)

    self._mb_host = QLineEdit(str(get_gui_default("protocol_hub.modbus_host")))
    self._mb_host.setFixedWidth(130)
    self._mb_port = QSpinBox()
    self._mb_port.setRange(1, 65535)
    self._mb_port.setValue(get_gui_int_default("protocol_hub.modbus_port"))
    self._mb_port.setFixedWidth(70)
    self._mb_unit = QSpinBox()
    self._mb_unit.setRange(1, 247)
    self._mb_unit.setValue(get_gui_int_default("protocol_hub.modbus_unit_id"))
    self._mb_unit.setFixedWidth(60)
    self._mb_timeout = QDoubleSpinBox()
    self._mb_timeout.setRange(0.5, 30)
    self._mb_timeout.setValue(
        get_gui_float_default("protocol_hub.modbus_timeout_sec")
    )
    self._mb_timeout.setFixedWidth(60)

    for label, w_ in [("主机:", self._mb_host), ("端口:", self._mb_port),
                       ("从站 ID:", self._mb_unit), ("超时(s):", self._mb_timeout)]:
        cf.addWidget(QLabel(label))
        cf.addWidget(w_)
        self._apply_input_style(w_)

    self._mb_connect_btn = self._btn("连接", _SUCCESS)
    self._mb_connect_btn.setFixedWidth(70)
    self._mb_connect_btn.clicked.connect(self._on_modbus_connect)
    self._mb_disconnect_btn = self._btn("断开", _ERROR)
    self._mb_disconnect_btn.setFixedWidth(70)
    self._mb_disconnect_btn.clicked.connect(self._on_modbus_disconnect)
    self._mb_status_lbl = QLabel("● 未连接")
    self._mb_status_lbl.setStyleSheet(f"color: {_ERROR}; font-size: 11px; font-weight: 600;")
    cf.addWidget(self._mb_connect_btn)
    cf.addWidget(self._mb_disconnect_btn)
    cf.addWidget(self._mb_status_lbl)
    layout.addWidget(conn_box)

    splitter = QSplitter(Qt.Orientation.Horizontal)
    splitter.setHandleWidth(4)
    splitter.setStyleSheet(f"QSplitter::handle {{ background: {_BORDER}; }}")

    # 读操作面板
    read_panel = QGroupBox("读取寄存器")
    read_panel.setStyleSheet(self._group_style())
    rl = QVBoxLayout(read_panel)
    rh = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)
    self._mb_fc_sel = QComboBox()
    self._mb_fc_sel.addItems(["FC03 保持寄存器", "FC04 输入寄存器",
                               "FC01 线圈状态", "FC02 离散量输入"])
    self._mb_fc_sel.setFixedWidth(160)
    self._apply_input_style(self._mb_fc_sel)
    self._mb_read_addr = QSpinBox()
    self._mb_read_addr.setRange(0, 65535)
    self._mb_read_addr.setFixedWidth(70)
    self._apply_input_style(self._mb_read_addr)
    self._mb_read_cnt = QSpinBox()
    self._mb_read_cnt.setRange(1, 125)
    self._mb_read_cnt.setValue(
        get_gui_int_default("protocol_hub.modbus_read_count")
    )
    self._mb_read_cnt.setFixedWidth(60)
    self._apply_input_style(self._mb_read_cnt)
    read_btn = self._btn("读取一次", _CYAN)
    read_btn.clicked.connect(self._on_modbus_read)

    self._poll_cb = QCheckBox("自动轮询")
    self._poll_cb.setStyleSheet(f"color: {_TEXT_PRIMARY}; font-size: 11px;")
    self._poll_cb.toggled.connect(self._on_poll_toggle)
    self._poll_interval = QSpinBox()
    self._poll_interval.setRange(500, 60000)
    self._poll_interval.setValue(
        get_gui_int_default("protocol_hub.modbus_poll_interval_ms")
    )
    self._poll_interval.setSuffix(" ms")
    self._poll_interval.setFixedWidth(90)
    self._apply_input_style(self._poll_interval)

    for label, w_ in [("功能码:", self._mb_fc_sel), ("起始地址:", self._mb_read_addr),
                        ("数量:", self._mb_read_cnt)]:
        rh.addWidget(QLabel(label))
        rh.addWidget(w_)
    rh.addWidget(read_btn)
    rh.addWidget(self._poll_cb)
    rh.addWidget(self._poll_interval)
    rl.addLayout(rh)

    # 结果表格
    self._mb_reg_table = QTableWidget()
    self._mb_reg_table.setColumnCount(3)
    self._mb_reg_table.setHorizontalHeaderLabels(["地址", "值(DEC)", "值(HEX)"])
    self._mb_reg_table.horizontalHeader().setSectionResizeMode(
        QHeaderView.ResizeMode.Stretch
    )
    self._mb_reg_table.setAlternatingRowColors(True)
    self._mb_reg_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    self._mb_reg_table.setStyleSheet(f"""
        QTableWidget {{ background: {_BG_PRIMARY}; color: {_TEXT_PRIMARY};
                       border: none; font-size: 12px; }}
        QHeaderView::section {{ background: {_BG_SURFACE}; color: {_TEXT_MUTED};
                                border: none; padding: 4px; font-size: 10px; }}
        QTableWidget::item:alternate {{ background: #0D1120; }}
    """)
    rl.addWidget(self._mb_reg_table, 1)
    splitter.addWidget(read_panel)

    # 写操作面板
    write_panel = QGroupBox("写入寄存器")
    write_panel.setStyleSheet(self._group_style())
    wl = QVBoxLayout(write_panel)
    wf = QFormLayout()
    self._mb_write_fc = QComboBox()
    self._mb_write_fc.addItems(["FC06 写单个寄存器", "FC16 写多个寄存器", "FC05 写单个线圈"])
    self._apply_input_style(self._mb_write_fc)
    self._mb_write_addr = QSpinBox()
    self._mb_write_addr.setRange(0, 65535)
    self._apply_input_style(self._mb_write_addr)
    self._mb_write_val = QLineEdit(str(get_gui_default("protocol_hub.modbus_write_value")))
    self._mb_write_val.setPlaceholderText("单个值，或多值用逗号分隔（如 100,200,300）")
    self._apply_input_style(self._mb_write_val)
    wf.addRow("功能码:", self._mb_write_fc)
    wf.addRow("目标地址:", self._mb_write_addr)
    wf.addRow("写入值:", self._mb_write_val)
    write_btn = self._btn("▶ 执行写入", _WARN)
    write_btn.clicked.connect(self._on_modbus_write)
    wl.addLayout(wf)
    wl.addWidget(write_btn)

    self._mb_log = QTextEdit()
    self._mb_log.setReadOnly(True)
    self._mb_log.setStyleSheet(f"""
        QTextEdit {{ background: {_BG_PRIMARY}; border: 1px solid {_BORDER};
                    border-radius: 6px; color: {_TEXT_PRIMARY};
            font-size: 11px; font-family: 'Cascadia Code', 'Consolas', 'Courier New'; }}
    """)
    wl.addWidget(self._mb_log, 1)
    splitter.addWidget(write_panel)

    splitter.setSizes([650, 500])
    layout.addWidget(splitter, 1)
    return w

def _make_mqtt_tab(self) -> QWidget:
    w = QWidget()
    layout = QVBoxLayout(w)
    layout.setContentsMargins(12, 12, 12, 12)
    layout.setSpacing(10)

    # 连接配置
    conn_box = QGroupBox("MQTT 连接配置")
    conn_box.setStyleSheet(self._group_style())
    ch = ResponsiveFlowLayout(conn_box, horizontal_spacing=10, vertical_spacing=8)
    ch.setContentsMargins(12, 12, 12, 12)

    self._mq_host = QLineEdit(str(get_gui_default("protocol_hub.mqtt_host")))
    self._mq_host.setFixedWidth(130)
    self._mq_port = QSpinBox()
    self._mq_port.setRange(1, 65535)
    self._mq_port.setValue(get_gui_int_default("protocol_hub.mqtt_port"))
    self._mq_port.setFixedWidth(70)
    self._mq_client_id = QLineEdit(str(get_gui_default("protocol_hub.mqtt_client_id")))
    self._mq_client_id.setFixedWidth(120)
    self._mq_user = QLineEdit()
    self._mq_user.setPlaceholderText("用户名（可选）")
    self._mq_user.setFixedWidth(100)
    self._mq_pass = QLineEdit()
    self._mq_pass.setEchoMode(QLineEdit.EchoMode.Password)
    self._mq_pass.setPlaceholderText("密码（可选）")
    self._mq_pass.setFixedWidth(100)
    self._mq_tls = QCheckBox("TLS")
    self._mq_tls.setChecked(bool(mqtt_defaults().get("use_tls", False)))

    for label, w_ in [
        ("Broker 地址:", self._mq_host),
        ("端口:", self._mq_port),
        ("客户端 ID:", self._mq_client_id),
        ("用户名:", self._mq_user),
        ("密码:", self._mq_pass),
    ]:
        field = QWidget()
        field.setObjectName("MQTTConnectionField")
        field_layout = QHBoxLayout(field)
        field_layout.setContentsMargins(0, 0, 0, 0)
        field_layout.setSpacing(5)
        field_layout.addWidget(QLabel(label))
        field_layout.addWidget(w_)
        ch.addWidget(field)
        self._apply_input_style(w_)
    ch.addWidget(self._mq_tls)

    self._mq_connect_btn = self._btn("连接", _SUCCESS)
    self._mq_connect_btn.setFixedWidth(70)
    self._mq_connect_btn.clicked.connect(self._on_mqtt_connect)
    self._mq_disconnect_btn = self._btn("断开", _ERROR)
    self._mq_disconnect_btn.setFixedWidth(70)
    self._mq_disconnect_btn.clicked.connect(self._on_mqtt_disconnect)
    self._mq_status_lbl = QLabel("● 未连接")
    self._mq_status_lbl.setStyleSheet(f"color: {_ERROR}; font-size: 11px; font-weight: 600;")
    ch.addWidget(self._mq_connect_btn)
    ch.addWidget(self._mq_disconnect_btn)
    ch.addWidget(self._mq_status_lbl)
    layout.addWidget(conn_box)

    # 订阅/发布 并排
    splitter = QSplitter(Qt.Orientation.Horizontal)
    splitter.setHandleWidth(4)
    splitter.setStyleSheet(f"QSplitter::handle {{ background: {_BORDER}; }}")

    # 发布面板
    pub_box = QGroupBox("发布消息")
    pub_box.setStyleSheet(self._group_style())
    pl = QVBoxLayout(pub_box)
    pf = QFormLayout()
    self._mq_pub_topic = QLineEdit(str(get_gui_default("protocol_hub.mqtt_publish_topic")))
    self._apply_input_style(self._mq_pub_topic)
    self._mq_pub_qos = QComboBox()
    self._mq_pub_qos.addItems(["QoS 0 - 至多一次", "QoS 1 - 至少一次", "QoS 2 - 仅一次"])
    self._apply_input_style(self._mq_pub_qos)
    pf.addRow("主题:", self._mq_pub_topic)
    pf.addRow("QoS:", self._mq_pub_qos)
    pl.addLayout(pf)
    self._mq_pub_payload = QTextEdit()
    self._mq_pub_payload.setPlaceholderText(
        '消息内容（支持 JSON 格式）\n'
        '示例: {"type":"fire","conf":0.95,"location":"A区"}'
    )
    self._mq_pub_payload.setFixedHeight(100)
    self._mq_pub_payload.setStyleSheet(f"""
        QTextEdit {{ background: {_BG_PRIMARY}; border: 1px solid {_BORDER};
                    border-radius: 6px; color: {_TEXT_PRIMARY};
            font-size: 11px; font-family: 'Cascadia Code', 'Consolas', 'Courier New'; }}
    """)
    pl.addWidget(self._mq_pub_payload)
    pub_row = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)
    fmt_btn = self._btn("格式化 JSON", _INDIGO)
    fmt_btn.clicked.connect(self._on_format_json)
    send_btn = self._btn("▶ 发布", _ORANGE)
    send_btn.clicked.connect(self._on_mqtt_publish)
    pub_row.addWidget(fmt_btn)
    pub_row.addWidget(send_btn)
    pl.addLayout(pub_row)
    pl.addWidget(QLabel("发布历史:"))
    self._mq_pub_log = QTextEdit()
    self._mq_pub_log.setReadOnly(True)
    self._mq_pub_log.setStyleSheet(f"""
        QTextEdit {{ background: {_BG_PRIMARY}; border: 1px solid {_BORDER};
                    border-radius: 6px; color: {_TEXT_PRIMARY};
            font-size: 11px; font-family: 'Cascadia Code', 'Consolas', 'Courier New'; }}
    """)
    pl.addWidget(self._mq_pub_log, 1)
    splitter.addWidget(pub_box)

    # 订阅面板
    sub_box = QGroupBox("订阅 & 消息接收")
    sub_box.setStyleSheet(self._group_style())
    sl = QVBoxLayout(sub_box)
    sh = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)
    self._mq_sub_topic = QLineEdit(str(get_gui_default("protocol_hub.mqtt_subscribe_topic")))
    self._apply_input_style(self._mq_sub_topic)
    sub_btn = self._btn("订阅", _SUCCESS)
    sub_btn.clicked.connect(self._on_mqtt_subscribe)
    unsub_btn = self._btn("取消订阅", _ERROR)
    unsub_btn.clicked.connect(self._on_mqtt_unsubscribe)
    sh.addWidget(self._mq_sub_topic, 1)
    sh.addWidget(sub_btn)
    sh.addWidget(unsub_btn)
    sl.addLayout(sh)

    # 订阅列表
    self._mq_sub_table = QTableWidget()
    self._mq_sub_table.setColumnCount(1)
    self._mq_sub_table.setHorizontalHeaderLabels(["已订阅主题"])
    self._mq_sub_table.horizontalHeader().setSectionResizeMode(
        0, QHeaderView.ResizeMode.Stretch
    )
    self._mq_sub_table.setFixedHeight(90)
    self._mq_sub_table.setStyleSheet(f"""
        QTableWidget {{ background: {_BG_PRIMARY}; color: {_TEXT_PRIMARY};
                       border: none; font-size: 12px; }}
        QHeaderView::section {{ background: {_BG_SURFACE}; color: {_TEXT_MUTED};
                                border: none; padding: 4px; font-size: 10px; }}
    """)
    sl.addWidget(self._mq_sub_table)

    sl.addWidget(QLabel("消息接收流:"))
    self._mq_recv_log = QTextEdit()
    self._mq_recv_log.setReadOnly(True)
    self._mq_recv_log.setStyleSheet(f"""
        QTextEdit {{ background: {_BG_PRIMARY}; border: 1px solid {_BORDER};
                    border-radius: 6px; color: {_TEXT_PRIMARY};
            font-size: 11px; font-family: 'Cascadia Code', 'Consolas', 'Courier New'; }}
    """)
    sl.addWidget(self._mq_recv_log, 1)

    clear_btn = QPushButton("清除记录")
    clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    clear_btn.setStyleSheet(f"""
        QPushButton {{ background: transparent; border: 1px solid {_BORDER};
                      border-radius: 6px; color: {_TEXT_MUTED}; font-size: 11px; padding: 3px 10px; }}
        QPushButton:hover {{ border-color: {_CYAN}; color: {_CYAN}; }}
    """)
    clear_btn.clicked.connect(self._mq_recv_log.clear)
    sl.addWidget(clear_btn)
    splitter.addWidget(sub_box)

    splitter.setSizes([560, 600])
    layout.addWidget(splitter, 1)
    return w

def install_protocol_hub_page_tabs(page_cls) -> None:
    page_cls._make_modbus_tab = _make_modbus_tab
    page_cls._make_mqtt_tab = _make_mqtt_tab


__all__ = [
    "_make_modbus_tab",
    "_make_mqtt_tab",
    "install_protocol_hub_page_tabs",
]
