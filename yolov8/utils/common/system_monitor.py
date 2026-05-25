#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hardware Monitor Engine (Legacy Shim)
该模块已被整合至 yolov8.utils.system_health。
"""

from yolov8.utils.system.system_health import get_monitor_thread_class

# 为了保持向后兼容，导出 SystemMonitorThread
SystemMonitorThread = get_monitor_thread_class()
