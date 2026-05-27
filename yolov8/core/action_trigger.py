#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/core/action_trigger.py — 感知→执行全自动硬件联动闭环

职责：
  - 监听 AlertRuleEngine 的报警事件
  - 根据规则中的 modbus_action 和 mqtt_action 配置，自动向 PLC 发送线圈/寄存器指令
    或向 MQTT Broker 发布消息，实现"视觉检测 → 工业硬件响应"的无人值守自动化闭环
  - 连接池复用：多条规则共享同一 TCP 连接实例，避免频繁握手开销
  - 全部操作异步线程执行，不影响推理主线程
  - 操作结果写入 AuditLogger 留痕

严禁在此模块引入任何 Qt / GUI 依赖。
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from yolov8.core.protocol_runtime_config import (
    int_or_default as _int_or_default,
    load_runtime_config as _load_config,
    modbus_defaults,
    mqtt_defaults,
)

logger = logging.getLogger(__name__)


# ── 联动动作数据结构 ──────────────────────────────────────────────────────────

@dataclass
class ModbusAction:
    """
    Modbus-TCP 写线圈/寄存器动作。
    host / port 可覆盖全局默认值（来自 config.yaml）。
    """
    host: str           = ""
    port: int           = 0
    function_code: int  = 5
    address: int        = 0
    value: Any          = True  # 线圈: True/False；寄存器: int；多值: list

    @classmethod
    def from_dict(cls, d: dict, defaults: dict | None = None) -> "ModbusAction":
        merged = dict(defaults or {})
        merged.update({k: v for k, v in (d or {}).items() if v not in ("", None)})
        return cls(
            host=str(merged.get("host", "") or ""),
            port=_int_or_default(merged.get("port"), 0),
            function_code=_int_or_default(merged.get("function_code"), 5),
            address=_int_or_default(merged.get("address"), 0),
            value=merged.get("value", True),
        )

    def to_dict(self) -> dict:
        return {
            "host": self.host,
            "port": self.port,
            "function_code": self.function_code,
            "address": self.address,
            "value": self.value,
        }


@dataclass
class MQTTAction:
    """MQTT 发布动作。"""
    broker: str  = ""
    port: int    = 0
    topic: str   = ""
    payload: str = ""
    qos: int     = 0

    @classmethod
    def from_dict(cls, d: dict, defaults: dict | None = None) -> "MQTTAction":
        merged = dict(defaults or {})
        merged.update({k: v for k, v in (d or {}).items() if v not in ("", None)})
        return cls(
            broker=str(merged.get("broker", "") or ""),
            port=_int_or_default(merged.get("port"), 0),
            topic=str(merged.get("topic", "") or ""),
            payload=str(merged.get("payload", "") or ""),
            qos=_int_or_default(merged.get("qos"), 0),
        )

    def to_dict(self) -> dict:
        return {
            "broker": self.broker,
            "port": self.port,
            "topic": self.topic,
            "payload": self.payload,
            "qos": self.qos,
        }


# ── 联动代理（主类）──────────────────────────────────────────────────────────

class ActionTrigger:
    """
    感知→执行联动代理。

    注册到 AlertRuleEngine 后，监听所有报警回调，
    根据报警规则中的 modbus_action / mqtt_action 配置自动下发工业指令。

    使用示例::

        trigger = ActionTrigger(cfg=cfg)
        engine.register_listener(trigger.on_alert_event)
    """

    def __init__(self, cfg: Any = None) -> None:
        self._cfg = _load_config(cfg)
        self._modbus_defaults = self._build_modbus_defaults()
        self._mqtt_defaults = self._build_mqtt_defaults()
        # Modbus 连接池：key = "host:port" → ModbusTCPClient
        self._modbus_pool: Dict[str, Any] = {}
        self._pool_lock = threading.Lock()

    def _build_modbus_defaults(self) -> dict:
        return modbus_defaults(self._cfg)

    def _build_mqtt_defaults(self) -> dict:
        defaults = mqtt_defaults(self._cfg)
        defaults["payload"] = ""
        return defaults

    def _normalize_modbus_action(self, action: ModbusAction) -> ModbusAction:
        data = action.to_dict()
        if not data.get("host"):
            data.pop("host", None)
        if not data.get("port"):
            data.pop("port", None)
        return ModbusAction.from_dict(data, self._modbus_defaults)

    def _normalize_mqtt_action(self, action: MQTTAction) -> MQTTAction:
        data = action.to_dict()
        for key in ("broker", "topic"):
            if not data.get(key):
                data.pop(key, None)
        if not data.get("port"):
            data.pop("port", None)
        return MQTTAction.from_dict(data, self._mqtt_defaults)

    def on_alert_event(self, event: Any) -> None:
        """
        报警事件回调（由 AlertRuleEngine 在触发时调用）。
        event: AlertEvent（含 rule_id, rule_name 等字段）
        """
        # 从规则注册表拿到扩展字段
        modbus_cfg = getattr(event, "_modbus_action", None)
        mqtt_cfg   = getattr(event, "_mqtt_action",   None)

        if modbus_cfg or mqtt_cfg:
            threading.Thread(
                target=self._dispatch,
                args=(event, modbus_cfg, mqtt_cfg),
                daemon=True,
            ).start()

    def dispatch_modbus(self, action: ModbusAction) -> bool:
        """手动触发一次 Modbus 写指令（供 GUI 联动测试按钮调用）。"""
        return self._exec_modbus(self._normalize_modbus_action(action))

    def dispatch_mqtt(self, action: MQTTAction, extra: dict | None = None) -> bool:
        """手动触发一次 MQTT 发布（供 GUI 联动测试按钮调用）。"""
        return self._exec_mqtt(self._normalize_mqtt_action(action), extra or {})

    # ------------------------------------------------------------------
    # 内部分发
    # ------------------------------------------------------------------

    def _dispatch(
        self,
        event: Any,
        modbus_cfg: Optional[dict],
        mqtt_cfg: Optional[dict],
    ) -> None:
        rule_name = getattr(event, "rule_name", "unknown")

        if modbus_cfg:
            try:
                action = ModbusAction.from_dict(modbus_cfg, self._modbus_defaults)
                ok = self._exec_modbus(action)
                self._audit_protocol(
                    "modbus",
                    f"write_fc{action.function_code}",
                    f"{action.host}:{action.port}",
                    f"addr={action.address} val={action.value}",
                    ok,
                    getattr(event, "rule_id", ""),
                    None,
                )
                logger.info(
                    f"[ActionTrigger] Modbus 联动 {'✅' if ok else '❌'} "
                    f"规则={rule_name} addr={action.address} val={action.value}"
                )
            except Exception as exc:
                logger.warning(f"[ActionTrigger] Modbus 执行失败: {exc}")

        if mqtt_cfg:
            try:
                action = MQTTAction.from_dict(mqtt_cfg, self._mqtt_defaults)
                extra = {
                    "rule_id":   getattr(event, "rule_id", ""),
                    "rule_name": rule_name,
                    "ts":        getattr(event, "triggered_at", time.time()),
                    "matched":   getattr(event, "matched_classes", []),
                }
                ok = self._exec_mqtt(action, extra)
                self._audit_protocol(
                    "mqtt",
                    "publish",
                    f"{action.broker}:{action.port}/{action.topic}",
                    action.payload,
                    ok,
                    getattr(event, "rule_id", ""),
                    action.topic,
                )
                logger.info(
                    f"[ActionTrigger] MQTT 联动 {'✅' if ok else '❌'} "
                    f"规则={rule_name} topic={action.topic}"
                )
            except Exception as exc:
                logger.warning(f"[ActionTrigger] MQTT 执行失败: {exc}")

    def _exec_modbus(self, action: ModbusAction) -> bool:
        """执行 Modbus 写指令，复用连接池。"""
        try:
            from yolov8.core.protocols.modbus_client import ModbusTCPClient
        except ImportError:
            logger.warning("[ActionTrigger] ModbusTCPClient 不可用")
            return False

        key = f"{action.host}:{action.port}"
        with self._pool_lock:
            client = self._modbus_pool.get(key)
            if client is None or not client.is_connected:
                client = ModbusTCPClient(host=action.host, port=action.port)
                ok = bool(client.connect())
                if not ok:
                    logger.warning(f"[ActionTrigger] Modbus 连接失败: {key}")
                    return False
                self._modbus_pool[key] = client

        fc = action.function_code
        addr = action.address
        val  = action.value
        try:
            if fc == 5:
                ok = bool(client.write_single_coil(addr, bool(val)))
            elif fc == 6:
                ok = bool(client.write_single_register(addr, int(val)))
            elif fc == 15:
                ok = bool(client.write_multiple_coils(addr, list(val)))
            elif fc == 16:
                ok = bool(client.write_multiple_registers(addr, list(val)))
            else:
                logger.warning(f"[ActionTrigger] 不支持的功能码: FC{fc}")
                return False
            return ok
        except Exception as exc:
            logger.warning(f"[ActionTrigger] Modbus 写入异常，将重置连接: {exc}")
            with self._pool_lock:
                self._modbus_pool.pop(key, None)
            return False

    def _exec_mqtt(self, action: MQTTAction, extra: dict) -> bool:
        """执行 MQTT 发布，每次短连接（绑定 paho 时）或原生 socket。"""
        try:
            from yolov8.core.protocols.mqtt_client import MQTTClient, MQTTConfig
        except ImportError:
            logger.warning("[ActionTrigger] MQTTClient 不可用")
            return False

        client = MQTTClient(
            MQTTConfig(
                host=action.broker,
                port=action.port,
                client_id=str(self._mqtt_defaults.get("client_id") or "yolov8_action_trigger"),
                qos_default=action.qos,
            )
        )
        ok = bool(client.connect())
        if not ok:
            return False

        try:
            payload_str = action.payload
            # 如果 payload 是模板 "{}"，用 extra 填充
            if payload_str.strip() in ("{}", ""):
                payload_str = json.dumps(extra, ensure_ascii=False)
            return bool(client.publish(action.topic, payload_str, qos=action.qos))
        finally:
            try:
                client.disconnect()
            except Exception:
                pass

    def _audit_protocol(
        self,
        protocol: str,
        operation: str,
        target: str,
        payload: str,
        success: bool,
        rule_id: str,
        mqtt_topic: Optional[str],
    ) -> None:
        """异步写入协议操作到审计日志。"""
        try:
            from yolov8.core.audit_logger import AuditLogger, ProtocolOpRecord
            record = ProtocolOpRecord(
                ts=time.time(),
                protocol=protocol,
                operation=operation,
                target=target,
                payload=str(payload)[:256],
                success=success,
            )
            AuditLogger.instance().log_protocol(record)
        except Exception:
            pass


__all__ = ["ActionTrigger", "ModbusAction", "MQTTAction"]
