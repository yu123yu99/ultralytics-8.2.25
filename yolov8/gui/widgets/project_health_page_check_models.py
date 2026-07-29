#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared project health check models and constants."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

STATUS_OK = "ok"

STATUS_WARN = "warn"

STATUS_FAIL = "fail"

KNOWN_MOJIBAKE_TOKENS = (
    "\u9225",
    "\u9234",
    "\u9242",
    "\u95b3",
    "\u95b4",
    "\u93cd\u56e7",
    "\u93bd\u52eb",
    "\u934d\u5fd5\u792c",
    "\u95c1",
    "\u6d93\u3126",
    "\u9359\u5fd5",
    "\ufffd",
)

SKIP_DIR_NAMES = {
    "__pycache__",
    ".git",
    ".idea",
    ".pytest_cache",
    ".vscode",
    "cache",
    "datasets",
    "htmlcov",
    "logs",
    "models",
    "runs",
    "temp",
    "tmp",
    "weights",
}

TEXT_SUFFIXES = {".py", ".ini", ".toml", ".yaml", ".yml", ".md", ".txt", ".ps1"}

MODEL_ASSET_SUFFIXES = {".pt", ".pth", ".onnx", ".engine"}

UNIFIED_MODEL_DIR = Path("yolov8") / "weights"

FIELD_CHECK_PORT_KEYS = (
    "api.port",
    "server.port",
    "web.port",
    "rtsp.port",
    "mqtt.port",
    "modbus.tcp_port",
)

FIELD_CHECK_DEFAULT_PORTS = (8000, 8554, 1883)

@dataclass(frozen=True)
class HealthCheckResult:
    """单项健康检查结果。"""

    name: str
    status: str
    detail: str
    suggestion: str = "无需处理"

@dataclass(frozen=True)
class ConfigPathIssue:
    """config.yaml 中缺失的路径配置项。"""

    label: str
    dotted_key: str
    raw_path: str
    resolved_path: Path

CONFIG_PATH_ENTRIES = (
    ("默认模型", "model.paths.default"),
    ("视频模型", "model.paths.video"),
    ("摄像头模型", "model.paths.webcam"),
    ("推理模型", "prediction.model_path"),
    ("训练模型", "training.model_path"),
    ("数据配置", "paths.data_config"),
    ("数据集路径", "data.dataset_path"),
    ("深度模型", "vision.depth.model_path"),
)

OPTIONAL_CONFIG_PATH_KEYS = frozenset(
    {
        "vision.depth.model_path",
    }
)

def get_project_root() -> Path:
    """返回仓库根目录（支持打包环境与源码环境自动适配）。"""
    import sys
    if getattr(sys, 'frozen', False):
        return Path(sys.executable).parent.resolve()
    return Path(__file__).resolve().parents[3]

def status_to_text(status: str) -> str:
    return {
        STATUS_OK: "正常",
        STATUS_WARN: "提醒",
        STATUS_FAIL: "异常",
    }.get(status, "未知")

def summarize_results(results: list[HealthCheckResult]) -> dict[str, int]:
    return {
        "total": len(results),
        STATUS_OK: sum(1 for item in results if item.status == STATUS_OK),
        STATUS_WARN: sum(1 for item in results if item.status == STATUS_WARN),
        STATUS_FAIL: sum(1 for item in results if item.status == STATUS_FAIL),
    }

__all__ = [
    "CONFIG_PATH_ENTRIES",
    "ConfigPathIssue",
    "FIELD_CHECK_DEFAULT_PORTS",
    "FIELD_CHECK_PORT_KEYS",
    "HealthCheckResult",
    "KNOWN_MOJIBAKE_TOKENS",
    "MODEL_ASSET_SUFFIXES",
    "OPTIONAL_CONFIG_PATH_KEYS",
    "SKIP_DIR_NAMES",
    "STATUS_FAIL",
    "STATUS_OK",
    "STATUS_WARN",
    "TEXT_SUFFIXES",
    "UNIFIED_MODEL_DIR",
    "get_project_root",
    "status_to_text",
    "summarize_results",
]
