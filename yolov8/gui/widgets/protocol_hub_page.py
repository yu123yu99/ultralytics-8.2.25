#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""工业协议中心页面运行逻辑。"""
from __future__ import annotations

import json
import logging
from typing import Optional

from PySide6.QtCore import Q_ARG, QMetaObject, QTimer, Qt, Signal
from PySide6.QtWidgets import QTableWidgetItem, QWidget

from yolov8.core.protocol_runtime_config import mqtt_defaults
from yolov8.gui.utils.text_edit import append_plain_text
from yolov8.gui.widgets.gui_defaults import get_gui_default
from yolov8.gui.widgets.protocol_hub_page_helpers import (
    _ERROR,
    _MQTTConnectThread,
    _ModbusOpThread,
    _SUCCESS,
    _TEXT_MUTED,
)
from yolov8.gui.widgets.protocol_hub_page_sections import (
    install_protocol_hub_page_sections,
)
from yolov8.gui.widgets.protocol_hub_page_tabs import install_protocol_hub_page_tabs

logger = logging.getLogger(__name__)


class ProtocolHubPage(QWidget):
    """Modbus-TCP 与 MQTT 工业协议控制中心。"""

    _mqtt_message_ready = Signal(str)
    _mqtt_log_ready = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._modbus: Optional[object] = None
        self._mqtt: Optional[object] = None
        self._poll_timer = QTimer(self)
        self._poll_timer.timeout.connect(self._on_modbus_poll)
        self._prev_reg_vals: list[int] = []
        self._setup_ui()
        self._mqtt_message_ready.connect(self._append_mqtt_message)
        self._mqtt_log_ready.connect(self._mq_pub_log.append)

    def _set_status_label(self, label, text: str, color: str) -> None:
        label.setText(text)
        label.setStyleSheet(f"color: {color}; font-size: 11px; font-weight: 600;")

    def _set_status_label_queued(self, label, text: str, color: str) -> None:
        style = f"color: {color}; font-size: 11px; font-weight: 600;"
        QMetaObject.invokeMethod(
            label,
            "setText",
            Qt.ConnectionType.QueuedConnection,
            Q_ARG(str, text),
        )
        QMetaObject.invokeMethod(
            label,
            "setStyleSheet",
            Qt.ConnectionType.QueuedConnection,
            Q_ARG(str, style),
        )

    def _on_modbus_connect(self) -> None:
        from yolov8.core.protocols.modbus_client import ModbusTCPClient

        self._modbus = ModbusTCPClient(
            host=self._mb_host.text().strip(),
            port=self._mb_port.value(),
            unit_id=self._mb_unit.value(),
            timeout=self._mb_timeout.value(),
        )
        self._modbus.register_status_callback(self._on_mb_status_msg)
        self._mb_log.append("正在连接 Modbus 从站...")
        try:
            ok = self._modbus.connect()
        except Exception as exc:
            logger.error("[ProtocolHub] Modbus connect failed: %s", exc, exc_info=True)
            self._set_status_label(self._mb_status_lbl, "连接失败", _ERROR)
            self._mb_log.append(f"Modbus 连接失败: {exc}")
            return
        if ok:
            self._set_status_label(self._mb_status_lbl, "已连接", _SUCCESS)
        else:
            self._set_status_label(self._mb_status_lbl, "连接失败", _ERROR)

    def _on_mb_status_msg(self, msg: str) -> None:
        QMetaObject.invokeMethod(
            self._mb_log,
            "append",
            Qt.ConnectionType.QueuedConnection,
            Q_ARG(str, msg),
        )

    def _on_modbus_disconnect(self) -> None:
        self._poll_timer.stop()
        if self._modbus:
            self._modbus.close()
        self._set_status_label(self._mb_status_lbl, "已断开", _TEXT_MUTED)

    def _on_modbus_read(self) -> None:
        if not self._modbus:
            self._mb_log.append("请先连接 Modbus 从站。")
            return

        op_map = {
            0: "read_hr",
            1: "read_ir",
            2: "read_coils",
            3: "read_di",
        }
        op = op_map.get(self._mb_fc_sel.currentIndex(), "read_hr")
        thread = _ModbusOpThread(
            self._modbus,
            op,
            self._mb_read_addr.value(),
            self._mb_read_cnt.value(),
            parent=self,
        )
        thread.result_ready.connect(self._on_modbus_result)
        thread.error_occurred.connect(lambda err: self._mb_log.append(f"错误: {err}"))
        thread.start()

    def _on_modbus_result(self, values: list, desc: str) -> None:
        self._mb_log.append(f"{desc}: {values}")
        base_addr = self._mb_read_addr.value()
        self._mb_reg_table.setRowCount(0)
        changed_rows = set()
        for index, value in enumerate(values):
            if index < len(self._prev_reg_vals) and self._prev_reg_vals[index] != value:
                changed_rows.add(index)
            row = self._mb_reg_table.rowCount()
            self._mb_reg_table.insertRow(row)
            self._mb_reg_table.setItem(row, 0, QTableWidgetItem(str(base_addr + index)))
            dec_item = QTableWidgetItem(str(value))
            hex_item = QTableWidgetItem(f"0x{int(value):04X}")
            if index in changed_rows:
                dec_item.setForeground(Qt.GlobalColor.yellow)
                hex_item.setForeground(Qt.GlobalColor.yellow)
            self._mb_reg_table.setItem(row, 1, dec_item)
            self._mb_reg_table.setItem(row, 2, hex_item)
        self._prev_reg_vals = list(values)

    def _on_modbus_write(self) -> None:
        if not self._modbus:
            self._mb_log.append("请先连接 Modbus 从站。")
            return
        raw = self._mb_write_val.text().strip()
        try:
            values = [int(item.strip()) for item in raw.split(",") if item.strip()]
        except ValueError:
            self._mb_log.append("写入值必须是用逗号分隔的整数。")
            return
        if not values:
            self._mb_log.append("写入值为空。")
            return

        fc_index = self._mb_write_fc.currentIndex()
        if fc_index == 0:
            op, write_values = "write_sr", values[:1]
        elif fc_index == 1:
            op, write_values = "write_mr", values
        else:
            op, write_values = "write_coil", values[:1]

        thread = _ModbusOpThread(
            self._modbus,
            op,
            self._mb_write_addr.value(),
            1,
            write_values,
            parent=self,
        )
        thread.log_line.connect(self._mb_log.append)
        thread.error_occurred.connect(lambda err: self._mb_log.append(f"错误: {err}"))
        thread.start()

    def _on_poll_toggle(self, checked: bool) -> None:
        if checked:
            self._poll_timer.start(self._poll_interval.value())
        else:
            self._poll_timer.stop()

    def _on_modbus_poll(self) -> None:
        self._on_modbus_read()

    def _on_mqtt_connect(self) -> None:
        from yolov8.core.protocols.mqtt_client import MQTTClient, MQTTConfig

        if self._mqtt:
            self._mqtt.disconnect()
        defaults = mqtt_defaults()
        config = MQTTConfig(
            host=self._mq_host.text().strip(),
            port=self._mq_port.value(),
            client_id=self._mq_client_id.text().strip()
            or str(get_gui_default("protocol_hub.mqtt_client_id")),
            keepalive=defaults.get("keepalive", 60),
            username=self._mq_user.text().strip()
            or str(defaults.get("username") or ""),
            password=self._mq_pass.text().strip()
            or str(defaults.get("password") or ""),
            use_tls=self._mq_tls.isChecked(),
            qos_default=self._mq_pub_qos.currentIndex(),
            clean_session=defaults.get("clean_session", True),
            tls_ca_file=str(defaults.get("tls_ca_file") or ""),
            tls_cert_file=str(defaults.get("tls_cert_file") or ""),
            tls_key_file=str(defaults.get("tls_key_file") or ""),
            tls_insecure=defaults.get("tls_insecure", False),
            will_topic=str(defaults.get("will_topic") or ""),
            will_payload=defaults.get("will_payload", ""),
            will_qos=defaults.get("will_qos", 0),
            will_retain=defaults.get("will_retain", False),
        )
        self._mqtt = MQTTClient(config)
        self._mqtt.on_message = self._on_mqtt_message
        self._mqtt.on_connect = self._on_mqtt_connected
        self._mqtt.on_disconnect = self._on_mqtt_disconnected
        self._mqtt.on_error = self._on_mqtt_error

        thread = _MQTTConnectThread(self._mqtt, parent=self)
        thread.connected_ok.connect(self._on_mqtt_connected)
        thread.log_line.connect(self._mq_pub_log.append)
        thread.start()

    def _on_mqtt_connected(self, ok: bool) -> None:
        if ok:
            self._set_status_label_queued(self._mq_status_lbl, "已连接", _SUCCESS)
        else:
            self._set_status_label_queued(self._mq_status_lbl, "连接失败", _ERROR)

    def _on_mqtt_disconnected(self) -> None:
        self._set_status_label_queued(
            self._mq_status_lbl,
            "已断开",
            _TEXT_MUTED,
        )

    def _on_mqtt_error(self, message: str) -> None:
        self._mqtt_log_ready.emit(f"MQTT 错误: {message}")

    def _on_mqtt_disconnect(self) -> None:
        client, self._mqtt = self._mqtt, None
        if client:
            client.disconnect()
        self._set_status_label(self._mq_status_lbl, "已断开", _TEXT_MUTED)

    def _on_mqtt_subscribe(self) -> None:
        topic = self._mq_sub_topic.text().strip()
        if not topic or not self._mqtt:
            return
        if not self._mqtt.subscribe(topic):
            self._mq_pub_log.append(f"订阅失败: {topic}")
            return
        for row in range(self._mq_sub_table.rowCount()):
            if self._mq_sub_table.item(row, 0).text() == topic:
                self._mq_pub_log.append(f"已更新订阅: {topic}")
                return
        row = self._mq_sub_table.rowCount()
        self._mq_sub_table.insertRow(row)
        self._mq_sub_table.setItem(row, 0, QTableWidgetItem(topic))
        self._mq_pub_log.append(f"已订阅: {topic}")

    def _on_mqtt_unsubscribe(self) -> None:
        items = self._mq_sub_table.selectedItems()
        if not items:
            return
        row = items[0].row()
        topic = self._mq_sub_table.item(row, 0).text()
        if not self._mqtt or not self._mqtt.unsubscribe(topic):
            self._mq_pub_log.append(f"取消订阅失败: {topic}")
            return
        self._mq_sub_table.removeRow(row)
        self._mq_pub_log.append(f"已取消订阅: {topic}")

    def _on_mqtt_publish(self) -> None:
        if not self._mqtt:
            self._mq_pub_log.append("请先连接 MQTT Broker。")
            return
        topic = self._mq_pub_topic.text().strip()
        payload = self._mq_pub_payload.toPlainText().strip()
        qos = self._mq_pub_qos.currentIndex()
        try:
            ok = self._mqtt.publish(topic, payload, qos=qos)
        except Exception as exc:
            logger.error("[ProtocolHub] MQTT publish failed: %s", exc, exc_info=True)
            self._mq_pub_log.append(f"发布失败: {exc}")
            return

        import datetime

        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        status = "已发布" if ok else "发布失败"
        self._mq_pub_log.append(f"[{timestamp}] {status} -> {topic}")

    def _on_mqtt_message(self, topic: str, payload) -> None:
        import datetime

        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        if isinstance(payload, dict):
            payload_str = json.dumps(payload, ensure_ascii=False, indent=2)
        else:
            payload_str = str(payload)
        self._mqtt_message_ready.emit(
            f"[{timestamp}] {topic}\n{payload_str}"
        )

    def _append_mqtt_message(self, message: str) -> None:
        append_plain_text(self._mq_recv_log, message)

    def _on_format_json(self) -> None:
        raw = self._mq_pub_payload.toPlainText().strip()
        try:
            parsed = json.loads(raw)
            self._mq_pub_payload.setPlainText(
                json.dumps(parsed, indent=2, ensure_ascii=False)
        )
        except Exception:
            self._mq_pub_log.append("消息内容不是有效 JSON，已跳过格式化。")


    def closeEvent(self, event) -> None:
        self._poll_timer.stop()
        try:
            self._on_modbus_disconnect()
        except Exception:
            logger.debug("ProtocolHub 页面关闭时停止 Modbus 失败", exc_info=True)
        try:
            self._on_mqtt_disconnect()
        except Exception:
            logger.debug("ProtocolHub 页面关闭时停止 MQTT 失败", exc_info=True)
        super().closeEvent(event)


install_protocol_hub_page_tabs(ProtocolHubPage)
install_protocol_hub_page_sections(ProtocolHubPage)

__all__ = ["ProtocolHubPage"]
