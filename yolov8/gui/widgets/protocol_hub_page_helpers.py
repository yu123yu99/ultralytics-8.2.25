#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helper classes and shared UI constants for ProtocolHubPage."""
from __future__ import annotations

import logging

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)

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
_INDIGO = "#6366F1"


class _ModbusOpThread(QThread):
    result_ready = Signal(list, str)
    error_occurred = Signal(str)
    log_line = Signal(str)

    def __init__(
        self,
        client,
        op: str,
        address: int,
        count: int,
        write_vals=None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._client = client
        self._op = op
        self._address = address
        self._count = count
        self._write_vals = write_vals or []

    def run(self) -> None:
        try:
            if self._op == "read_hr":
                values = self._client.read_holding_registers(self._address, self._count)
                self.result_ready.emit(values, self._range_desc("Read holding registers"))
            elif self._op == "read_ir":
                values = self._client.read_input_registers(self._address, self._count)
                self.result_ready.emit(values, self._range_desc("Read input registers"))
            elif self._op == "read_coils":
                values = self._client.read_coils(self._address, self._count)
                self.result_ready.emit(values, self._range_desc("Read coils"))
            elif self._op == "read_di":
                values = self._client.read_discrete_inputs(self._address, self._count)
                self.result_ready.emit(values, self._range_desc("Read discrete inputs"))
            elif self._op == "write_sr":
                ok = self._client.write_single_register(self._address, self._write_vals[0])
                self.log_line.emit(self._write_desc(ok, f"Write register {self._address} = {self._write_vals[0]}"))
            elif self._op == "write_mr":
                ok = self._client.write_multiple_registers(self._address, self._write_vals)
                end = self._address + len(self._write_vals) - 1
                self.log_line.emit(self._write_desc(ok, f"Write registers [{self._address}..{end}]"))
            elif self._op == "write_coil":
                value = bool(self._write_vals[0])
                ok = self._client.write_single_coil(self._address, value)
                self.log_line.emit(self._write_desc(ok, f"Write coil {self._address} = {value}"))
            else:
                self.error_occurred.emit(f"Unsupported Modbus operation: {self._op}")
        except Exception as exc:
            self.error_occurred.emit(str(exc))

    def _range_desc(self, prefix: str) -> str:
        return f"{prefix} [{self._address}..{self._address + self._count - 1}]"

    @staticmethod
    def _write_desc(ok: bool, message: str) -> str:
        return f"{'OK' if ok else 'FAILED'} {message}"


class _MQTTConnectThread(QThread):
    connected_ok = Signal(bool)
    log_line = Signal(str)

    def __init__(self, client, parent=None) -> None:
        super().__init__(parent)
        self._client = client

    def run(self) -> None:
        self.log_line.emit("Connecting to MQTT broker...")
        try:
            ok = self._client.connect()
        except Exception as exc:
            logger.error("[ProtocolHub] MQTT connect failed: %s", exc, exc_info=True)
            self.connected_ok.emit(False)
            self.log_line.emit(f"MQTT connection failed: {exc}")
            return
        self.connected_ok.emit(ok)
        self.log_line.emit("MQTT connected" if ok else "MQTT connection failed")


__all__ = [
    "_BG_CARD",
    "_BG_PRIMARY",
    "_BG_SURFACE",
    "_BORDER",
    "_CYAN",
    "_ERROR",
    "_INDIGO",
    "_MQTTConnectThread",
    "_ModbusOpThread",
    "_ORANGE",
    "_SUCCESS",
    "_TEXT_DIM",
    "_TEXT_MUTED",
    "_TEXT_PRIMARY",
    "_WARN",
]
