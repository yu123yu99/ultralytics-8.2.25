#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
路径兼容垫片 — api_auth
将 yolov8.utils.api_auth 转发到 yolov8.utils.api.api_auth
由架构师智能体维护 (2026-02-22)
"""
from yolov8.utils.api.api_auth import (
    APIAuthenticator,
    AuthMethod,
    APIKey,
    create_api_authenticator,
)

__all__ = [
    "APIAuthenticator",
    "AuthMethod",
    "APIKey",
    "create_api_authenticator",
]
