#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Darknet toolchain discovery and project retargeting helpers."""
from __future__ import annotations

from pathlib import Path
import os
import re
import shutil
import subprocess
from typing import Callable

from yolov8.utils.common.process_utils import prepare_subprocess_command
from yolov8.utils.common.runtime_paths import split_config_path_list
from yolov8.utils.yolo_ecosystem_runtime_constants import (
    _DARKNET_MSBUILD_PATHS_ENV,
    _DARKNET_VSWHERE_ENV,
    _WINDOWS_SDK_INCLUDE_ROOTS_ENV,
)


def _configured_vswhere_path() -> Path | None:
    configured = os.environ.get(_DARKNET_VSWHERE_ENV, "").strip()
    if configured:
        return Path(configured).expanduser()
    for env_key in ("ProgramFiles(x86)", "ProgramFiles"):
        root = os.environ.get(env_key, "").strip()
        if root:
            return Path(root) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    return None


def _query_vswhere_msbuild_paths(vswhere: Path) -> list[Path]:
    try:
        command = prepare_subprocess_command(
            (
                str(vswhere),
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.Component.MSBuild",
                "-find",
                r"MSBuild\**\Bin\MSBuild.exe",
            )
        )
        result = subprocess.run(  # noqa: S603 - executable resolved above
            command,
            capture_output=True,
            text=True,
            check=False,
            encoding="utf-8",
            errors="replace",
        )
    except Exception:
        return []
    return [Path(line.strip()) for line in (result.stdout or "").splitlines() if line.strip()]


def _default_visual_studio_msbuild_paths() -> list[Path]:
    candidates: list[Path] = []
    install_layouts = (
        ("ProgramFiles", "2022", ("BuildTools", "Community", "Professional", "Enterprise")),
        ("ProgramFiles(x86)", "2019", ("BuildTools", "Community", "Professional", "Enterprise")),
    )
    for env_key, version, editions in install_layouts:
        root = os.environ.get(env_key, "").strip()
        if not root:
            continue
        for edition in editions:
            candidates.append(
                Path(root)
                / "Microsoft Visual Studio"
                / version
                / edition
                / "MSBuild"
                / "Current"
                / "Bin"
                / "MSBuild.exe"
            )
    return candidates


def _default_dotnet_msbuild_paths() -> list[Path]:
    windows_root = os.environ.get("WINDIR", "").strip() or os.environ.get("SystemRoot", "").strip()
    if not windows_root:
        return []
    return [
        Path(windows_root) / "Microsoft.NET" / "Framework64" / "v4.0.30319" / "MSBuild.exe",
        Path(windows_root) / "Microsoft.NET" / "Framework" / "v4.0.30319" / "MSBuild.exe",
    ]


def _candidate_msbuild_paths(*, which: Callable[[str], str | None] = shutil.which) -> list[Path]:
    candidates: list[Path] = []
    for raw in split_config_path_list(os.environ.get(_DARKNET_MSBUILD_PATHS_ENV)):
        candidates.append(Path(raw).expanduser())
    for name in ("MSBuild.exe", "msbuild"):
        resolved = which(name)
        if resolved:
            candidates.append(Path(resolved))

    vswhere = _configured_vswhere_path()
    if vswhere is not None and vswhere.exists():
        candidates.extend(_query_vswhere_msbuild_paths(vswhere))

    candidates.extend(_default_visual_studio_msbuild_paths())
    candidates.extend(_default_dotnet_msbuild_paths())

    unique: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        raw = str(path)
        if not raw or raw in seen or not path.exists():
            continue
        seen.add(raw)
        unique.append(path)
    return unique


def _msbuild_has_cpp_targets(msbuild_path: Path) -> bool:
    env_vc_targets = os.environ.get("VCTargetsPath", "").strip()
    if env_vc_targets:
        env_candidate = Path(env_vc_targets) / "Microsoft.Cpp.Default.props"
        if env_candidate.exists():
            return True

    for parent in msbuild_path.parents:
        vc_root = parent / "Microsoft" / "VC"
        if vc_root.exists():
            try:
                if any(vc_root.rglob("Microsoft.Cpp.Default.props")):
                    return True
            except OSError:
                continue  # noqa: S112 - inaccessible Visual Studio installations are ignored during discovery
    return False


def _resolve_darknet_msbuild(*, which: Callable[[str], str | None] = shutil.which) -> tuple[Path | None, bool]:
    candidates = _candidate_msbuild_paths(which=which)
    for candidate in candidates:
        if _msbuild_has_cpp_targets(candidate):
            return candidate, True
    return (candidates[0], False) if candidates else (None, False)


def _classify_darknet_build_failure(output: str) -> str:
    text = str(output or "")
    lowered = text.lower()
    if "windows sdk" in lowered or "msb8036" in lowered:
        return "Darknet 构建失败：当前工程要求 Windows SDK 8.1，但本机未安装对应 SDK。"
    if "microsoft.cpp.default.props" in lowered or "microsoft.cpp.props" in lowered or "vctargetspath" in lowered:
        return (
            "Darknet 源码已存在，但当前机器缺少 Visual C++ Build Tools / C++ MSBuild targets，"
            "还无法自动编译出 darknet.exe。请安装 Visual Studio C++ Build Tools 后重试。"
        )
    if "platformtoolset" in lowered or "v140" in lowered:
        return "Darknet 构建失败：当前机器缺少兼容的 MSVC PlatformToolset（如 v140/v14x）。"
    if "opencv" in lowered:
        return "Darknet 构建失败：当前工程需要 OpenCV 相关头文件或库，但本机未就绪。"
    if "pthreadvc2.lib" in lowered or "pthreadgc2.dll" in lowered:
        return "Darknet 构建失败：缺少 pthread 运行库或链接配置未就绪。"
    return "Darknet 自动构建失败，请查看日志并补齐本机编译依赖后重试。"


def _candidate_windows_sdk_include_roots() -> list[Path]:
    candidates = [Path(raw).expanduser() for raw in split_config_path_list(os.environ.get(_WINDOWS_SDK_INCLUDE_ROOTS_ENV))]
    program_files_x86 = os.environ.get("ProgramFiles(x86)", "").strip()
    if program_files_x86:
        candidates.append(Path(program_files_x86) / "Windows Kits" / "10" / "Include")
    return candidates


def _detect_latest_windows_sdk_version() -> str:
    include_root = next((path for path in _candidate_windows_sdk_include_roots() if path.exists()), None)
    if include_root is None:
        return ""
    versions = sorted(
        [
            path.name
            for path in include_root.iterdir()
            if path.is_dir() and re.match(r"^\d+\.\d+\.\d+\.\d+$", path.name)
        ],
        reverse=True,
    )
    return versions[0] if versions else ""


def _detect_latest_platform_toolset(msbuild_path: Path) -> str:
    candidates: list[str] = []
    for parent in msbuild_path.parents:
        vc_root = parent / "Microsoft" / "VC"
        if not vc_root.exists():
            continue
        for platform_dir in vc_root.glob("v*/Platforms/x64/PlatformToolsets"):
            try:
                for toolset_dir in platform_dir.iterdir():
                    if toolset_dir.is_dir() and re.match(r"^v\d+$", toolset_dir.name):
                        candidates.append(toolset_dir.name)
            except OSError:
                continue  # noqa: S112 - inaccessible toolset directories are ignored during discovery
    candidates = sorted(set(candidates), reverse=True)
    return candidates[0] if candidates else ""


def _retarget_darknet_windows_sdk(
    target: Path,
    *,
    latest_sdk: str,
    on_step: Callable[[str], None] | None = None,
) -> str:
    if not latest_sdk:
        return ""

    patched_any = False
    for project_file in (target / "build" / "darknet").glob("*.vcxproj"):
        original = project_file.read_text(encoding="utf-8")
        patched = re.sub(
            r"<WindowsTargetPlatformVersion>[^<]+</WindowsTargetPlatformVersion>",
            f"<WindowsTargetPlatformVersion>{latest_sdk}</WindowsTargetPlatformVersion>",
            original,
            count=1,
        )
        if patched != original:
            project_file.write_text(patched, encoding="utf-8")
            patched_any = True

    if patched_any and on_step is not None:
        on_step(f"已将 Darknet 工程的 Windows SDK 版本重定向到本机已安装版本：{latest_sdk}")
    return latest_sdk if patched_any else ""


def _retarget_darknet_platform_toolset(
    target: Path,
    *,
    latest_toolset: str,
    on_step: Callable[[str], None] | None = None,
) -> str:
    if not latest_toolset:
        return ""

    patched_any = False
    for project_file in (target / "build" / "darknet").glob("*.vcxproj"):
        original = project_file.read_text(encoding="utf-8")
        patched = re.sub(
            r"<PlatformToolset>[^<]+</PlatformToolset>",
            f"<PlatformToolset>{latest_toolset}</PlatformToolset>",
            original,
        )
        if patched != original:
            project_file.write_text(patched, encoding="utf-8")
            patched_any = True

    if patched_any and on_step is not None:
        on_step(f"已将 Darknet 工程的 PlatformToolset 重定向到本机可用版本：{latest_toolset}")
    return latest_toolset if patched_any else ""


__all__ = [
    "_candidate_msbuild_paths",
    "_candidate_windows_sdk_include_roots",
    "_classify_darknet_build_failure",
    "_configured_vswhere_path",
    "_default_dotnet_msbuild_paths",
    "_default_visual_studio_msbuild_paths",
    "_detect_latest_platform_toolset",
    "_detect_latest_windows_sdk_version",
    "_msbuild_has_cpp_targets",
    "_query_vswhere_msbuild_paths",
    "_resolve_darknet_msbuild",
    "_retarget_darknet_platform_toolset",
    "_retarget_darknet_windows_sdk",
]
