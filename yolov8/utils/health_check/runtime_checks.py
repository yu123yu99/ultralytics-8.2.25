#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime, dependency, asset, disk, and text-integrity health checks."""
from __future__ import annotations

import importlib
import importlib.util
import logging
import platform
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

from yolov8.utils.common.runtime_paths import (
    is_source_checkout,
    resolve_runtime_path,
)
from yolov8.utils.health_check.check_models import (
    KNOWN_MOJIBAKE_TOKENS,
    MODEL_ASSET_SUFFIXES,
    SKIP_DIR_NAMES,
    STATUS_FAIL,
    STATUS_OK,
    STATUS_WARN,
    TEXT_SUFFIXES,
    UNIFIED_MODEL_DIR,
    HealthCheckResult,
)
from yolov8.utils.environment_version_guard import collect_runtime_version_status


logger = logging.getLogger(__name__)


def _is_source_runtime() -> bool:
    return not getattr(sys, "frozen", False) and is_source_checkout()


def _check_project_root(root: Path) -> HealthCheckResult:
    if _is_source_runtime():
        required = [root / "yolov8", root / "tests", root / "config.yaml"]
        missing = [path.name for path in required if not path.exists()]
        if missing:
            return HealthCheckResult(
                "项目根目录",
                STATUS_FAIL,
                f"缺少关键路径: {', '.join(missing)}",
                "请确认当前工作目录是否为项目根目录。",
            )
        return HealthCheckResult("项目根目录", STATUS_OK, str(root))

    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return HealthCheckResult(
            "运行目录",
            STATUS_FAIL,
            f"无法创建用户运行目录 {root}: {exc}",
            "请通过 YOLOV8_HOME 指定一个可写目录。",
        )
    return HealthCheckResult("运行目录", STATUS_OK, f"用户运行目录: {root}")

def _check_python_environment() -> HealthCheckResult:
    exe = Path(sys.executable)
    version = platform.python_version()
    if not exe.exists():
        return HealthCheckResult(
            "Python 环境",
            STATUS_FAIL,
            f"解释器不存在: {exe}",
            "请重新选择项目 Python 环境。",
        )
    return HealthCheckResult("Python 环境", STATUS_OK, f"{exe} | Python {version}")

def _check_runtime_version_alignment(root: Path) -> HealthCheckResult:
    checks = collect_runtime_version_status(root)
    warnings = [item for item in checks if item.status != STATUS_OK]
    detail = "；".join(item.detail for item in checks)
    suggestion = "；".join(item.suggestion for item in warnings if item.suggestion) or "无需处理"
    status = STATUS_WARN if warnings else STATUS_OK
    return HealthCheckResult("运行时版本", status, detail, suggestion)

def _check_pytest_config(root: Path) -> HealthCheckResult:
    if not _is_source_runtime():
        return HealthCheckResult(
            "测试配置",
            STATUS_OK,
            "安装发行版由包元数据管理，不要求携带源码测试配置",
        )
    pytest_ini = root / "pytest.ini"
    pyproject = root / "pyproject.toml"
    if not pytest_ini.exists():
        return HealthCheckResult(
            "测试配置",
            STATUS_FAIL,
            "未找到 pytest.ini",
            "请恢复 pytest.ini，保证 GUI 与单元测试配置可被 pytest 识别。",
        )
    pyproject_text = pyproject.read_text(encoding="utf-8") if pyproject.exists() else ""
    if "[tool.pytest.ini_options]" in pyproject_text:
        return HealthCheckResult(
            "测试配置",
            STATUS_WARN,
            "pytest.ini 与 pyproject.toml 同时包含 pytest 配置",
            "建议只保留 pytest.ini 作为唯一测试配置来源。",
        )
    return HealthCheckResult("测试配置", STATUS_OK, "pytest 配置来源统一为 pytest.ini")

def _check_model_assets(root: Path) -> HealthCheckResult:
    weights_dir = resolve_runtime_path(
        UNIFIED_MODEL_DIR,
        runtime_root=root,
        package_fallback=not _is_source_runtime(),
    )
    if not weights_dir.exists():
        return HealthCheckResult(
            "模型资产",
            STATUS_WARN,
            "未找到统一模型目录 yolov8/weights",
            "请将默认模型和新增模型统一放到 yolov8/weights 目录下，便于 GUI 自动管理。",
        )

    candidates = [
        path for path in weights_dir.rglob("*") if path.is_file() and path.suffix.lower() in MODEL_ASSET_SUFFIXES
    ]

    if not candidates:
        return HealthCheckResult(
            "模型资产",
            STATUS_WARN,
            "统一模型目录 yolov8/weights 中未找到模型文件",
            "请将 .pt/.pth/.onnx/.engine 模型文件放到 yolov8/weights 目录下。",
        )

    sample = sorted(path.name for path in candidates)[:4]
    return HealthCheckResult(
        "模型资产",
        STATUS_OK,
        f"统一模型目录 yolov8/weights 中发现 {len(candidates)} 个模型文件: {', '.join(sample)}",
    )

def _check_runtime_dirs(root: Path) -> HealthCheckResult:
    names = ("logs", "runs", "data")
    for name in names:
        try:
            (root / name).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.debug("Unable to create runtime directory %s: %s", root / name, exc)
    missing = [name for name in names if not (root / name).exists()]
    if missing:
        return HealthCheckResult(
            "运行目录",
            STATUS_WARN,
            f"缺少运行目录: {', '.join(missing)}",
            "目录通常会在运行时自动创建；如部署环境只读，请提前创建。",
        )
    return HealthCheckResult("运行目录", STATUS_OK, "logs、runs、data 目录均存在")

def _check_report_writable(root: Path) -> HealthCheckResult:
    report_dir = root / "runs" / "reports" / "health"
    try:
        report_dir.mkdir(parents=True, exist_ok=True)
        probe = report_dir / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
    except Exception as exc:
        return HealthCheckResult(
            "报告写入权限",
            STATUS_FAIL,
            f"无法写入诊断报告目录: {exc}",
            "请检查 runs/reports/health 的权限或磁盘状态。",
        )
    return HealthCheckResult("报告写入权限", STATUS_OK, f"可写入 {report_dir}")

def _check_disk_space(root: Path) -> HealthCheckResult:
    usage = shutil.disk_usage(root)
    free_gb = usage.free / (1024**3)
    total_gb = usage.total / (1024**3)
    detail = f"剩余 {free_gb:.1f} GB / 总计 {total_gb:.1f} GB"
    if free_gb < 2:
        return HealthCheckResult(
            "磁盘空间",
            STATUS_FAIL,
            detail,
            "剩余空间过低，请清理 runs、logs 或旧模型文件后再训练/导出。",
        )
    if free_gb < 10:
        return HealthCheckResult(
            "磁盘空间",
            STATUS_WARN,
            detail,
            "训练、导出和报告生成可能占用较多空间，建议预留 10 GB 以上。",
        )
    return HealthCheckResult("磁盘空间", STATUS_OK, detail)

def _check_requirement_files(root: Path) -> HealthCheckResult:
    if not _is_source_runtime():
        return HealthCheckResult(
            "依赖清单",
            STATUS_OK,
            "安装发行版依赖由包元数据管理",
        )
    required = ["requirements.txt", "requirements-gui.txt", "requirements-test.txt"]
    missing = [name for name in required if not (root / name).exists()]
    if missing:
        return HealthCheckResult(
            "依赖清单",
            STATUS_WARN,
            f"缺少依赖清单: {', '.join(missing)}",
            "建议补齐依赖清单，便于新机器复现环境。",
        )
    return HealthCheckResult("依赖清单", STATUS_OK, "基础、GUI、测试依赖清单均存在")

def _check_required_packages() -> HealthCheckResult:
    packages = {
        "numpy": ("NumPy", "numpy"),
        "cv2": ("OpenCV", "cv2"),
        "PySide6": ("PySide6", "PySide6"),
        "yaml": ("PyYAML", "yaml"),
        "torch": ("PyTorch", "torch"),
    }
    missing: list[str] = []
    versions: list[str] = []

    for module, (label, import_name) in packages.items():
        if importlib.util.find_spec(module) is None:
            missing.append(label)
            continue
        try:
            imported = importlib.import_module(import_name)
            version = getattr(imported, "__version__", "未知版本")
        except Exception:
            version = "可发现但无法读取版本"
        versions.append(f"{label}={version}")

    if missing:
        return HealthCheckResult(
            "关键依赖",
            STATUS_FAIL,
            f"缺少依赖: {', '.join(missing)}",
            "请在当前 Python 环境中安装 requirements 对应依赖。",
        )
    return HealthCheckResult("关键依赖", STATUS_OK, "；".join(versions))

def _check_cuda_runtime() -> HealthCheckResult:
    if importlib.util.find_spec("torch") is None:
        return HealthCheckResult(
            "CUDA 状态",
            STATUS_WARN,
            "未安装 PyTorch，无法检测 CUDA",
            "如需 GPU 推理/训练，请安装匹配 CUDA 的 PyTorch。",
        )
    try:
        import torch

        if torch.cuda.is_available():
            names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            return HealthCheckResult(
                "CUDA 状态",
                STATUS_OK,
                f"CUDA 可用，GPU: {', '.join(names)}",
            )
        return HealthCheckResult(
            "CUDA 状态",
            STATUS_WARN,
            "PyTorch 可用，但当前未检测到 CUDA GPU",
            "如果机器有 NVIDIA GPU，请检查驱动、CUDA 与 PyTorch 版本是否匹配。",
        )
    except Exception as exc:
        return HealthCheckResult(
            "CUDA 状态",
            STATUS_WARN,
            f"CUDA 检测失败: {exc}",
            "请在终端中单独验证 torch.cuda.is_available()。",
        )

def _check_text_integrity(
    root: Path,
    *,
    stop_requested: Callable[[], bool] | None = None,
) -> HealthCheckResult:
    hits: list[str] = []
    scanned = 0
    roots = (root / "yolov8", root / "main.py", root / "pytest.ini", root / "pyproject.toml")

    for base in roots:
        for path in _iter_text_files(root, base):
            if stop_requested is not None and stop_requested():
                return HealthCheckResult(
                    "文本编码",
                    STATUS_WARN,
                    f"检查已取消，取消前已扫描 {scanned} 个文本文件",
                    "需要完整结果时请重新执行项目健康检查。",
                )
            scanned += 1
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                hits.append(f"{path.relative_to(root)}: 非 UTF-8 文本")
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                has_bad_token = any(token in line for token in KNOWN_MOJIBAKE_TOKENS)
                has_private_use_char = any(0xE000 <= ord(char) <= 0xF8FF for char in line)
                if has_bad_token or has_private_use_char:
                    hits.append(f"{path.relative_to(root)}:{lineno}")
                    break

    if hits:
        detail = "; ".join(hits[:6])
        if len(hits) > 6:
            detail += f"; 另有 {len(hits) - 6} 处"
        return HealthCheckResult(
            "文本编码",
            STATUS_FAIL,
            detail,
            "请统一转为 UTF-8，并替换乱码/私用区异常字符。",
        )
    return HealthCheckResult("文本编码", STATUS_OK, f"已扫描 {scanned} 个文本文件，未发现已知乱码模式")

def _iter_text_files(project_root: Path, base: Path):
    if base.is_file():
        yield base
        return
    if not base.exists():
        return

    for path in base.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            parts = path.relative_to(project_root).parts
        except ValueError:
            parts = path.parts
        if any(part in SKIP_DIR_NAMES for part in parts):
            continue
        yield path

__all__ = [
    "_check_project_root",
    "_check_python_environment",
    "_check_runtime_version_alignment",
    "_check_pytest_config",
    "_check_model_assets",
    "_check_runtime_dirs",
    "_check_report_writable",
    "_check_disk_space",
    "_check_requirement_files",
    "_check_required_packages",
    "_check_cuda_runtime",
    "_check_text_integrity",
    "_iter_text_files",
]
