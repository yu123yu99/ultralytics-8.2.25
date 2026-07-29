# -*- coding: utf-8 -*-
"""Compatibility shim for relocated action_trigger module."""

from yolov8.apps.action_trigger import ActionTrigger, ModbusAction, MQTTAction

__all__ = ["ActionTrigger", "ModbusAction", "MQTTAction"]
