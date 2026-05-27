#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Field deployment diagnostics for the project health page."""
from __future__ import annotations

import importlib.util
import platform
import socket
from pathlib import Path

from yolov8.gui.widgets.project_health_page_check_models import (
    FIELD_CHECK_DEFAULT_PORTS,
    FIELD_CHECK_PORT_KEYS,
    MODEL_ASSET_SUFFIXES,
    STATUS_FAIL,
    STATUS_OK,
    STATUS_WARN,
    UNIFIED_MODEL_DIR,
    HealthCheckResult,
)
from yolov8.gui.widgets.project_health_page_config_checks import _get_nested, _load_yaml_file
from yolov8.core.stream_source_validator import (
    collect_configured_stream_targets,
    validate_configured_stream_sources,
)


class _DictConfig:
    def __init__(self, data: dict) -> None:
        self._data = data

    def get(self, key: str, default=None):
        return _get_nested(self._data, key) if _get_nested(self._data, key) is not None else default


def _page_api():
    from yolov8.gui.widgets import project_health_page_checks as checks_module

    return checks_module

def _check_field_camera() -> HealthCheckResult:
    if importlib.util.find_spec("cv2") is None:
        return HealthCheckResult(
            "摄像头",
            STATUS_WARN,
            "当前 Python 环境未安装 OpenCV，无法自动探测摄像头",
            "请先安装 opencv-python，或在 GUI 摄像头页手动选择视频源进行验证。",
        )

    try:
        import cv2

        backend = cv2.CAP_DSHOW if platform.system().lower() == "windows" else 0
        capture = cv2.VideoCapture(0, backend)
        opened = bool(capture.isOpened())
        capture.release()
    except Exception as exc:
        return HealthCheckResult(
            "摄像头",
            STATUS_WARN,
            f"摄像头探测失败：{exc}",
            "请检查摄像头权限、驱动、USB 连接，或确认设备没有被其他软件占用。",
        )

    if not opened:
        return HealthCheckResult(
            "摄像头",
            STATUS_WARN,
            "未检测到默认摄像头 0，或摄像头正被其他程序占用",
            "请确认摄像头已连接并授权，必要时在多摄像头页面改用正确的设备索引或 RTSP 地址。",
        )
    return HealthCheckResult("摄像头", STATUS_OK, "默认摄像头 0 可以打开")

def _check_configured_stream_sources(root: Path) -> HealthCheckResult:
    cfg_path = root / "config.yaml"
    try:
        config = _DictConfig(_load_yaml_file(cfg_path)) if cfg_path.exists() else _DictConfig({})
    except Exception as exc:
        return HealthCheckResult(
            "真实流验证",
            STATUS_WARN,
            f"无法读取 hardware_validation 配置: {exc}",
            "请先修复 config.yaml 后再执行真实摄像头/RTSP 验证。",
        )

    targets = collect_configured_stream_targets(config)
    if not targets:
        return HealthCheckResult(
            "真实流验证",
            STATUS_WARN,
            "未配置 hardware_validation.camera_sources 或 hardware_validation.rtsp_urls，未执行真实流验证。",
            "如需验证实机摄像头或 RTSP，请在 config.yaml 中配置对应源后重新运行现场诊断。",
        )

    results = validate_configured_stream_sources(config)
    failed = [result for result in results if not result.ok]
    passed = [result for result in results if result.ok]
    detail = (
        f"通过 {len(passed)}/{len(results)} 路；"
        + "；".join(
            f"{result.label or result.source}: {result.frames_seen} 帧"
            for result in passed[:3]
        )
    )
    if failed:
        failure_detail = "；".join(
            f"{result.label or result.source}: {result.error or '未收到帧'}"
            for result in failed[:3]
        )
        return HealthCheckResult(
            "真实流验证",
            STATUS_WARN,
            f"{detail}；失败：{failure_detail}",
            "请检查摄像头权限、RTSP 地址、网络连通性、账号密码和流媒体服务状态。",
        )

    return HealthCheckResult("真实流验证", STATUS_OK, detail)

def _check_field_models(root: Path) -> HealthCheckResult:
    weights_dir = root / UNIFIED_MODEL_DIR
    if not weights_dir.exists():
        return HealthCheckResult(
            "模型文件",
            STATUS_FAIL,
            "未找到统一模型目录 yolov8/weights",
            "请创建 yolov8/weights，并将训练后的 .pt/.onnx/.engine 模型放入该目录。",
        )

    model_files = sorted(
        path for path in weights_dir.rglob("*") if path.is_file() and path.suffix.lower() in MODEL_ASSET_SUFFIXES
    )
    if not model_files:
        return HealthCheckResult(
            "模型文件",
            STATUS_FAIL,
            "统一模型目录中没有可用模型文件",
            "请把默认模型或训练后的模型放入 yolov8/weights，再到模型库刷新。",
        )

    missing_defaults = _page_api().find_missing_config_paths(root)
    model_issues = [issue for issue in missing_defaults if "模型" in issue.label]
    if model_issues:
        detail = "；".join(f"{issue.label}={issue.raw_path}" for issue in model_issues[:3])
        return HealthCheckResult(
            "模型文件",
            STATUS_WARN,
            f"已发现 {len(model_files)} 个模型，但配置中仍有模型路径失效：{detail}",
            "请在健康中心的配置路径修复区选择正确模型，或在模型库设置默认推理/训练模型。",
        )

    return HealthCheckResult(
        "模型文件",
        STATUS_OK,
        f"统一模型目录可用，已发现 {len(model_files)} 个模型文件",
    )

def _check_field_config(root: Path) -> HealthCheckResult:
    cfg_path = root / "config.yaml"
    if not cfg_path.exists():
        return HealthCheckResult(
            "配置文件",
            STATUS_FAIL,
            "缺少 config.yaml，实机运行参数无法确认",
            "请从 config.example.yaml 复制生成 config.yaml，并根据本机路径补齐模型、数据集和推理参数。",
        )
    try:
        _load_yaml_file(cfg_path)
    except Exception as exc:
        return HealthCheckResult(
            "配置文件",
            STATUS_FAIL,
            f"config.yaml 解析失败：{exc}",
            "请检查 YAML 缩进、冒号、中文编码和路径转义。",
        )

    missing = _page_api().find_missing_config_paths(root)
    if missing:
        return HealthCheckResult(
            "配置文件",
            STATUS_WARN,
            f"发现 {len(missing)} 个配置路径不存在",
            "请在健康中心的配置路径修复区逐项修复，避免验证、训练或推理时找不到文件。",
        )
    return HealthCheckResult("配置文件", STATUS_OK, "config.yaml 可读取，关键路径未发现失效项")

def _check_field_ports(root: Path) -> HealthCheckResult:
    ports = _collect_field_ports(root)
    unavailable: list[int] = []
    for port in ports:
        if not _page_api()._is_port_available(port):
            unavailable.append(port)

    if unavailable:
        return HealthCheckResult(
            "端口占用",
            STATUS_WARN,
            f"以下端口可能已被占用：{', '.join(str(port) for port in unavailable)}",
            "请关闭占用端口的程序，或在 config.yaml 中修改 API、RTSP、MQTT 等服务端口后重启 GUI。",
        )

    return HealthCheckResult(
        "端口占用",
        STATUS_OK,
        f"常用服务端口可绑定：{', '.join(str(port) for port in ports)}",
    )

def _check_field_permissions(root: Path) -> HealthCheckResult:
    probe_dirs = [root / "runs", root / "logs", root / UNIFIED_MODEL_DIR]
    failures: list[str] = []
    for directory in probe_dirs:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            probe = directory / ".field_self_check_write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
        except Exception as exc:
            failures.append(f"{directory}: {exc}")

    if failures:
        return HealthCheckResult(
            "读写权限",
            STATUS_FAIL,
            "；".join(failures[:3]),
            "请确认项目目录不在只读位置，必要时以普通可写目录重新放置项目，或调整 Windows 文件夹权限。",
        )
    return HealthCheckResult("读写权限", STATUS_OK, "runs、logs、yolov8/weights 均可写入")

def _collect_field_ports(root: Path) -> list[int]:
    ports: list[int] = []
    cfg_path = root / "config.yaml"
    if cfg_path.exists():
        try:
            cfg = _load_yaml_file(cfg_path)
        except Exception:
            cfg = {}
        for dotted_key in FIELD_CHECK_PORT_KEYS:
            raw_port = _get_nested(cfg, dotted_key)
            try:
                port = int(raw_port)
            except (TypeError, ValueError):
                continue
            if 0 < port < 65536 and port not in ports:
                ports.append(port)
    for port in FIELD_CHECK_DEFAULT_PORTS:
        if port not in ports:
            ports.append(port)
    return ports

def _is_port_available(port: int) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", int(port)))
            return True
    except OSError:
        return False

__all__ = [
    "_check_configured_stream_sources",
    "_check_field_camera",
    "_check_field_models",
    "_check_field_config",
    "_check_field_ports",
    "_check_field_permissions",
    "_collect_field_ports",
    "_is_port_available",
]
