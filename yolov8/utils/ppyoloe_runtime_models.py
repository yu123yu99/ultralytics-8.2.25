#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Typed settings and results for PP-YOLOE runtime preparation."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import sys

from yolov8.utils.common.env_config import get_config_manager


class PPYOLOERuntimeState(str, Enum):
    ABSENT = "absent"
    SOURCE_ONLY = "source_only"
    DEPENDENCIES_MISSING = "dependencies_missing"
    REGISTERED = "registered"
    IMPORT_FAILED = "import_failed"
    READY = "ready"


@dataclass(frozen=True, slots=True)
class PPYOLOERequiredPackage:
    package: str
    module: str


@dataclass(frozen=True, slots=True)
class PPYOLOEPrepareSettings:
    python_executable: str
    repository_url: str
    branch: str
    required_packages: tuple[PPYOLOERequiredPackage, ...]
    install_missing_dependencies: bool
    install_full_requirements: bool
    command_timeout_seconds: float
    probe_timeout_seconds: float
    poll_interval_seconds: float
    terminate_timeout_seconds: float
    registration_filename: str
    gui_shutdown_timeout_ms: int

    def __post_init__(self) -> None:
        if not self.python_executable:
            raise ValueError("PP-YOLOE 准备解释器不能为空")
        if not self.repository_url:
            raise ValueError("PP-YOLOE 仓库地址不能为空")
        if not self.required_packages:
            raise ValueError("PP-YOLOE required_packages 不能为空")
        if self.command_timeout_seconds <= 0 or self.probe_timeout_seconds <= 0:
            raise ValueError("PP-YOLOE 命令与探针超时必须为正数")
        if self.poll_interval_seconds <= 0 or self.terminate_timeout_seconds < 0:
            raise ValueError("PP-YOLOE 进程轮询或终止超时配置无效")
        if self.gui_shutdown_timeout_ms < 0:
            raise ValueError("PP-YOLOE GUI 关闭等待时间不能为负数")
        if not self.registration_filename.endswith(".pth"):
            raise ValueError("PP-YOLOE 注册文件必须使用 .pth 后缀")
        if self.registration_filename != self.registration_filename.rsplit("/", 1)[-1]:
            raise ValueError("PP-YOLOE 注册文件名不能包含路径")
        if "\\" in self.registration_filename:
            raise ValueError("PP-YOLOE 注册文件名不能包含路径")


@dataclass(frozen=True, slots=True)
class PPYOLOERuntimeStatus:
    state: PPYOLOERuntimeState
    root_dir: str
    message: str
    source_available: bool = False
    registered: bool = False
    missing_modules: tuple[str, ...] = ()
    paddle_version: str = ""
    paddledet_version: str = ""
    paddledet_commit: str = ""
    probe_output: str = ""

    @property
    def ready(self) -> bool:
        return self.state is PPYOLOERuntimeState.READY


@dataclass(frozen=True, slots=True)
class PPYOLOEPrepareResult:
    success: bool
    cancelled: bool
    rolled_back: bool
    status: PPYOLOERuntimeStatus
    message: str
    command_log: tuple[str, ...] = field(default_factory=tuple)

    @property
    def family(self) -> str:
        return "ppyoloe"

    @property
    def display_name(self) -> str:
        return "PP-YOLOE"

    @property
    def root_dir(self) -> str:
        return self.status.root_dir

    @property
    def runtime_ready(self) -> bool:
        return self.status.ready


def _config_value(config, key: str):
    value = config.get(key, None)
    if value in (None, ""):
        raise ValueError(f"缺少 PP-YOLOE 准备配置：{key}")
    return value


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def load_ppyoloe_prepare_settings(config=None) -> PPYOLOEPrepareSettings:
    """Load all preparation behavior from the unified configuration layer."""
    config = config or get_config_manager()
    prefix = "ecosystem_runtime.ppyoloe.prepare"
    package_items = _config_value(config, f"{prefix}.required_packages")
    required_packages = tuple(
        PPYOLOERequiredPackage(
            package=str(item["package"]).strip(),
            module=str(item["module"]).strip(),
        )
        for item in package_items
        if isinstance(item, dict) and item.get("package") and item.get("module")
    )
    configured_python = str(config.get(f"{prefix}.python_executable", "") or "").strip()
    return PPYOLOEPrepareSettings(
        python_executable=configured_python or sys.executable,
        repository_url=str(_config_value(config, f"{prefix}.repository_url")).strip(),
        branch=str(config.get(f"{prefix}.branch", "") or "").strip(),
        required_packages=required_packages,
        install_missing_dependencies=_as_bool(_config_value(config, f"{prefix}.install_missing_dependencies")),
        install_full_requirements=_as_bool(_config_value(config, f"{prefix}.install_full_requirements")),
        command_timeout_seconds=float(_config_value(config, f"{prefix}.command_timeout_sec")),
        probe_timeout_seconds=float(_config_value(config, f"{prefix}.probe_timeout_sec")),
        poll_interval_seconds=float(_config_value(config, f"{prefix}.poll_interval_sec")),
        terminate_timeout_seconds=float(_config_value(config, f"{prefix}.terminate_timeout_sec")),
        registration_filename=str(_config_value(config, f"{prefix}.registration_filename")).strip(),
        gui_shutdown_timeout_ms=int(_config_value(config, f"{prefix}.gui_shutdown_timeout_ms")),
    )


__all__ = [
    "PPYOLOEPrepareResult",
    "PPYOLOEPrepareSettings",
    "PPYOLOERequiredPackage",
    "PPYOLOERuntimeState",
    "PPYOLOERuntimeStatus",
    "load_ppyoloe_prepare_settings",
]
