"""yolov8/core/protocols/__init__.py — 工业通信协议栈"""
from yolov8.core.protocols.modbus_client import ModbusTCPClient
from yolov8.core.protocols.mqtt_client import MQTTClient
# 2026-04-10 新增 OPC-UA
from yolov8.core.protocols.opcua_client import OPCUAClient, OPCUAConfig
from yolov8.core.protocols.handshake_manager import OPCUAHandshakeManager

__all__ = ["ModbusTCPClient", "MQTTClient", "OPCUAClient", "OPCUAConfig", "OPCUAHandshakeManager"]
