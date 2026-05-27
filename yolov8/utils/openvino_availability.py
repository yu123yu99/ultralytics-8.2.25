#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenVINO runtime availability helpers."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version as package_version
from importlib.util import find_spec

OPENVINO_INSTALL_HINT = (
    "当前环境未安装 OpenVINO，OpenVINO 导出不可用。"
    "请在当前 Python 环境中安装 openvino>=2024.0.0 后重试。"
)


@dataclass(frozen=True)
class OpenVINOAvailability:
    available: bool
    version: str = ""
    reason: str = ""


def is_openvino_available() -> bool:
    """Return whether OpenVINO can be imported in the active Python environment."""
    return get_openvino_status().available


def build_openvino_unavailable_hint() -> str:
    """Return the user-facing reason shown when OpenVINO is not installed."""
    return get_openvino_status().reason or OPENVINO_INSTALL_HINT


def get_openvino_status() -> OpenVINOAvailability:
    """Return a structured OpenVINO runtime status for UI and export guards."""
    if find_spec("openvino") is None:
        return OpenVINOAvailability(False, reason=OPENVINO_INSTALL_HINT)
    try:
        detected_version = package_version("openvino")
    except PackageNotFoundError:
        detected_version = ""
    return OpenVINOAvailability(True, version=detected_version)


__all__ = [
    "OPENVINO_INSTALL_HINT",
    "OpenVINOAvailability",
    "build_openvino_unavailable_hint",
    "get_openvino_status",
    "is_openvino_available",
]
