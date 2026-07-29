#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Jetson TensorRT and CUDA environment diagnostics."""

from __future__ import annotations

import importlib
import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Optional

from yolov8.utils.common.process_utils import resolve_executable
from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.config import get_config_manager
from yolov8.utils.jetson_config import JetsonSettings


class JetsonTensorRTHelper:
    """Inspect and explain the TensorRT runtime state on Jetson devices."""

    def __init__(
        self,
        logger: Any = None,
        config_manager: Any = None,
        settings: JetsonSettings | None = None,
    ) -> None:
        self.logger = logger if logger is not None else get_logger(__name__)
        self.config_manager = (
            config_manager
            if config_manager is not None
            else get_config_manager()
        )
        self.settings = settings or JetsonSettings.from_config(
            self.config_manager
        )
        self._tensorrt_available: bool | None = None
        self._tensorrt_version: str | None = None
        self._tensorrt_error: str | None = None
        self._cuda_available: bool | None = None
        self._cuda_version: str | None = None
        self._total_checks = 0
        self._successful_checks = 0
        self._failed_checks = 0
        self._optimization_suggestions_count = 0

    @staticmethod
    def _normalized_version(value: Any) -> str:
        text = str(value).strip() if value is not None else ""
        return text or "未知"

    @staticmethod
    def _path_exists(path: str) -> bool:
        try:
            return Path(path).exists()
        except (OSError, ValueError):
            return False

    def _read_device_model(self) -> str | None:
        path = Path(self.settings.device_model_path)
        try:
            if not path.is_file():
                return None
            text = path.read_text(
                encoding="utf-8",
                errors="replace",
            ).replace("\x00", "").strip()
            return text or None
        except (OSError, UnicodeError) as exc:
            self.logger.debug(
                "设备树型号读取失败: %s",
                exc,
                exc_info=True,
            )
            return None

    def _run_command(
        self,
        configured_command: str,
        *arguments: str,
    ) -> subprocess.CompletedProcess[str]:
        executable = resolve_executable(configured_command)
        return subprocess.run(  # noqa: S603 - resolved executable and fixed args
            [executable, *arguments],
            capture_output=True,
            text=True,
            timeout=self.settings.command_timeout_seconds,
            check=False,
        )

    def _record_check(self, available: bool) -> None:
        self._total_checks += 1
        if available:
            self._successful_checks += 1
        else:
            self._failed_checks += 1

    def is_jetson_device(self) -> bool:
        """Return whether configured Jetson hardware markers are present."""
        if any(
            self._path_exists(path)
            for path in self.settings.device_marker_paths
        ):
            return True
        if any(
            str(os.environ.get(name, "")).strip()
            for name in self.settings.environment_markers
        ):
            return True
        model = self._read_device_model()
        return bool(
            model
            and ("jetson" in model.lower() or "tegra" in model.lower())
        )

    def _parse_dpkg_tensorrt_version(self, output: str) -> str | None:
        for line in str(output or "").splitlines():
            parts = line.split()
            if len(parts) < 3 or parts[0].lower() != "ii":
                continue
            package_name = parts[1].lower()
            if any(
                marker in package_name
                for marker in self.settings.tensorrt_package_names
            ):
                return self._normalized_version(parts[2])
        return None

    def check_tensorrt_installation(
        self,
    ) -> tuple[bool, Optional[str], Optional[str]]:
        """Return TensorRT availability, version, and a stable error."""
        if self._tensorrt_available is not None:
            return (
                self._tensorrt_available,
                self._tensorrt_version,
                self._tensorrt_error,
            )

        try:
            tensorrt = importlib.import_module("tensorrt")
        except Exception as exc:
            self.logger.debug(
                "TensorRT Python 模块不可用: %s",
                exc,
            )
        else:
            version = self._normalized_version(
                getattr(tensorrt, "__version__", None)
            )
            self._tensorrt_available = True
            self._tensorrt_version = version
            self._tensorrt_error = None
            self._record_check(True)
            self.logger.info("TensorRT 已安装，版本: %s", version)
            return True, version, None

        try:
            result = self._run_command(
                self.settings.dpkg_command,
                "-l",
            )
            version = (
                self._parse_dpkg_tensorrt_version(result.stdout)
                if result.returncode == 0
                else None
            )
        except (OSError, subprocess.SubprocessError) as exc:
            self.logger.debug("dpkg 检查 TensorRT 失败: %s", exc)
            version = None
        if version is not None:
            self._tensorrt_available = True
            self._tensorrt_version = version
            self._tensorrt_error = None
            self._record_check(True)
            self.logger.info(
                "TensorRT 系统包已安装，版本: %s",
                version,
            )
            return True, version, None

        for path in self.settings.tensorrt_library_paths:
            if self._path_exists(path):
                version = "未知（库文件存在）"
                self._tensorrt_available = True
                self._tensorrt_version = version
                self._tensorrt_error = None
                self._record_check(True)
                self.logger.info("检测到 TensorRT 库文件: %s", path)
                return True, version, None

        error = "TensorRT 未安装或不可用"
        self._tensorrt_available = False
        self._tensorrt_version = None
        self._tensorrt_error = error
        self._record_check(False)
        self.logger.warning(error)
        return False, None, error

    @staticmethod
    def _parse_nvcc_version(output: str) -> str | None:
        match = re.search(
            r"\brelease\s+([^,\s]+)",
            str(output or ""),
            flags=re.IGNORECASE,
        )
        return match.group(1).strip() if match else None

    def check_cuda_installation(self) -> tuple[bool, Optional[str]]:
        """Return CUDA availability and version."""
        if self._cuda_available is not None:
            return self._cuda_available, self._cuda_version

        try:
            torch = importlib.import_module("torch")
            cuda_runtime = getattr(torch, "cuda", None)
            cuda_available = bool(
                cuda_runtime
                and callable(getattr(cuda_runtime, "is_available", None))
                and cuda_runtime.is_available()
            )
        except Exception as exc:
            self.logger.debug(
                "PyTorch CUDA 检查失败: %s",
                exc,
            )
            cuda_available = False
            torch = None
        if cuda_available:
            version = self._normalized_version(
                getattr(getattr(torch, "version", None), "cuda", None)
            )
            self._cuda_available = True
            self._cuda_version = version
            self._record_check(True)
            self.logger.info(
                "CUDA 可用（PyTorch），版本: %s",
                version,
            )
            return True, version

        try:
            result = self._run_command(
                self.settings.nvcc_command,
                "--version",
            )
            version = (
                self._parse_nvcc_version(result.stdout)
                if result.returncode == 0
                else None
            )
        except (OSError, subprocess.SubprocessError) as exc:
            self.logger.debug("nvcc 检查 CUDA 失败: %s", exc)
            version = None
        if version is not None:
            self._cuda_available = True
            self._cuda_version = version
            self._record_check(True)
            self.logger.info("CUDA 系统运行时已安装，版本: %s", version)
            return True, version

        for path in self.settings.cuda_paths:
            if self._path_exists(path):
                version = "未知（路径存在）"
                self._cuda_available = True
                self._cuda_version = version
                self._record_check(True)
                self.logger.info("检测到 CUDA 路径: %s", path)
                return True, version

        self._cuda_available = False
        self._cuda_version = None
        self._record_check(False)
        self.logger.warning("CUDA 未安装或不可用")
        return False, None

    def get_installation_guide(self) -> dict[str, list[str]]:
        """Return installation guidance for Jetson and desktop GPUs."""
        return {
            "jetson": [
                "Jetson设备TensorRT安装方法:",
                "",
                "方法1: 使用JetPack（推荐）",
                "  - TensorRT通常随JetPack一起安装",
                "  - 检查安装: dpkg -l | grep tensorrt",
                "  - 如果未安装，请重新刷写JetPack",
                "",
                "方法2: 手动安装TensorRT",
                "  - 从NVIDIA官网下载对应JetPack版本的TensorRT",
                "  - 下载地址: https://developer.nvidia.com/tensorrt",
                "  - 按NVIDIA提供的软件包说明完成安装",
                "",
                "验证安装:",
                "  python -c 'import tensorrt; print(tensorrt.__version__)'",
            ],
            "gpu": [
                "GPU设备TensorRT安装方法:",
                "",
                "1. 从NVIDIA官网下载与CUDA版本匹配的TensorRT",
                "   https://developer.nvidia.com/tensorrt",
                "",
                "2. 按下载包中的安装说明配置运行时和Python包",
                "",
                "3. 验证安装:",
                "   python -c 'import tensorrt; print(tensorrt.__version__)'",
            ],
        }

    def get_optimization_recommendations(self) -> list[str]:
        """Return recommendations derived from observed runtime state."""
        recommendations: list[str] = []
        self._optimization_suggestions_count += 1

        trt_available, _, _ = self.check_tensorrt_installation()
        if not trt_available:
            recommendations.extend(
                [
                    "安装TensorRT以获得最佳性能",
                    "TensorRT可以显著提升推理速度",
                ]
            )

        cuda_available, _ = self.check_cuda_installation()
        if not cuda_available:
            recommendations.append("确保CUDA正确安装和配置")

        if self.is_jetson_device():
            model = self._get_jetson_model()
            if model and "nano" in model.lower():
                recommendations.extend(
                    [
                        "Jetson Nano建议使用INT8量化以减少内存使用",
                        "考虑降低输入图像分辨率以提高速度",
                    ]
                )
            elif model and "xavier" in model.lower():
                recommendations.extend(
                    [
                        "Jetson Xavier可以使用FP16或INT8量化",
                        "可以支持更大的批次大小",
                    ]
                )

        recommendations.extend(
            [
                "使用TensorRT引擎格式进行推理",
                "启用混合精度训练（FP16）",
                "优化批次大小以平衡速度和内存",
                "使用NVIDIA提供的性能分析工具（如Nsight Systems）",
            ]
        )
        return list(dict.fromkeys(recommendations))

    def _get_jetson_model(self) -> Optional[str]:
        return self._read_device_model()

    def get_statistics(self) -> dict[str, Any]:
        """Return dependency-check counters and cached runtime state."""
        is_jetson = self.is_jetson_device()
        success_rate = (
            self._successful_checks / self._total_checks
            if self._total_checks
            else 0.0
        )
        return {
            "total_checks": self._total_checks,
            "successful_checks": self._successful_checks,
            "failed_checks": self._failed_checks,
            "success_rate": success_rate,
            "optimization_suggestions_count": (
                self._optimization_suggestions_count
            ),
            "is_jetson_device": is_jetson,
            "self.is_jetson_device": is_jetson,
            "tensorrt_available": self._tensorrt_available,
            "tensorrt_version": self._tensorrt_version,
            "cuda_available": self._cuda_available,
            "cuda_version": self._cuda_version,
        }

    def reset_statistics(self) -> None:
        self._total_checks = 0
        self._successful_checks = 0
        self._failed_checks = 0
        self._optimization_suggestions_count = 0

    def cleanup(self) -> None:
        self._tensorrt_available = None
        self._tensorrt_version = None
        self._tensorrt_error = None
        self._cuda_available = None
        self._cuda_version = None

    def __enter__(self) -> "JetsonTensorRTHelper":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.cleanup()
        return False

    def validate_tensorrt_setup(self) -> tuple[bool, list[str]]:
        """Validate Jetson identity and required TensorRT dependencies."""
        if not self.is_jetson_device():
            return False, ["当前设备不是Jetson设备"]

        issues: list[str] = []
        tensorrt_available, _, error = self.check_tensorrt_installation()
        if not tensorrt_available:
            issues.extend(
                [
                    f"TensorRT未安装: {error}",
                    "请参考安装指导安装TensorRT",
                ]
            )

        cuda_available, _ = self.check_cuda_installation()
        if not cuda_available:
            issues.extend(
                [
                    "CUDA未安装或不可用",
                    "TensorRT需要CUDA支持",
                ]
            )

        if not issues:
            self.logger.info("TensorRT 和 CUDA 配置检查通过")
        return not issues, issues

    def print_installation_guide(
        self,
        device_type: str = "jetson",
    ) -> None:
        """Print and log installation guidance for a supported device type."""
        guide = self.get_installation_guide()
        if device_type not in guide:
            self.logger.warning("未知设备类型: %s", device_type)
            return

        separator = "=" * 60
        print(separator)
        print("TensorRT安装指导")
        print(separator)
        self.logger.info(separator)
        self.logger.info("TensorRT安装指导")
        self.logger.info(separator)
        for line in guide[device_type]:
            print(line)
            self.logger.info(line)
        print(separator)
        self.logger.info(separator)


def check_jetson_tensorrt_setup(
    logger: Optional[logging.Logger] = None,
    config_manager: Any = None,
) -> tuple[bool, list[str]]:
    """Validate the current Jetson TensorRT setup."""
    helper = JetsonTensorRTHelper(
        logger=logger,
        config_manager=config_manager,
    )
    return helper.validate_tensorrt_setup()


def main() -> int:
    """Run the standalone Jetson diagnostic."""
    logging.basicConfig(level=logging.INFO)
    cli_logger = get_logger(__name__)
    helper = JetsonTensorRTHelper(cli_logger)

    print("=" * 60)
    print("Jetson TensorRT配置检查")
    print("=" * 60)
    is_jetson = helper.is_jetson_device()
    print(f"是否为Jetson设备: {is_jetson}")
    if not is_jetson:
        print("当前设备不是Jetson设备")
        return 0

    tensorrt_ok, version, _ = helper.check_tensorrt_installation()
    print(f"TensorRT状态: {'已安装' if tensorrt_ok else '未安装'}")
    if version:
        print(f"TensorRT版本: {version}")

    cuda_ok, cuda_version = helper.check_cuda_installation()
    print(f"CUDA状态: {'已安装' if cuda_ok else '未安装'}")
    if cuda_version:
        print(f"CUDA版本: {cuda_version}")

    is_valid, issues = helper.validate_tensorrt_setup()
    print(f"\n配置完整性: {'完整' if is_valid else '不完整'}")
    if issues:
        print("\n问题列表:")
        for issue in issues:
            print(f"  - {issue}")
        print("\n安装指导:")
        helper.print_installation_guide("jetson")
    return 0 if is_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "JetsonTensorRTHelper",
    "check_jetson_tensorrt_setup",
    "main",
]
