#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""External YOLO ecosystem runtime registry."""
from __future__ import annotations

import importlib
from importlib.util import find_spec
from pathlib import Path
import os
import shutil
import subprocess
import sys
from typing import Callable


from yolov8.utils.common.runtime_paths import (
    build_runtime_root_candidates,
    resolve_configured_path,
    split_config_path_list,
    unique_paths,
)

from yolov8.utils.yolo_ecosystem_runtime_constants import (
    EXTERNAL_YOLO_FAMILIES,
    _CONFIG_KEY_MAP,
    _DISPLAY_NAME_MAP,
    _ENV_KEY_MAP,
    _EXPORT_PYTHON_CONFIG_KEY_MAP,
    _EXPORT_PYTHON_ENV_KEY_MAP,
    _PPYOLOE_MODULE_CHECKS,
    _PPYOLOE_REQUIREMENT_PACKAGES,
    _REPO_URL_MAP,
    _RUNTIME_PYTHON_CONFIG_KEY_MAP,
    _RUNTIME_PYTHON_ENV_KEY_MAP,
    _RUNTIME_PYTHON_PROBE_TIMEOUT_CONFIG_KEY_MAP,
    _RUNTIME_PYTHON_PROBE_TIMEOUT_ENV_KEY_MAP,
    _SCRIPT_CANDIDATES,
    _YOLONAS_PYTHON_ENTRIES,
)
from yolov8.utils.yolo_ecosystem_runtime_python import probe_python_module
from yolov8.utils.yolo_ecosystem_runtime_results import EcosystemRuntimeInfo, EcosystemRuntimeInstallResult
from yolov8.utils.yolo_ecosystem_runtime_patches import (
    _patch_darknet_no_gpu_project_for_headless_build,
    _patch_ppyoloe_runtime_compatibility,
    _patch_yolor_runtime_compatibility,
    _patch_yolo_nas_runtime_compatibility,
)
from yolov8.utils.yolo_ecosystem_runtime_install_helpers import (
    _default_install_root,
    _persist_runtime_dir,
    _run_capture_command,
)
from yolov8.utils.yolo_ecosystem_runtime_darknet import (
    _candidate_msbuild_paths as _darknet_candidate_msbuild_paths,
    _candidate_windows_sdk_include_roots as _darknet_candidate_windows_sdk_include_roots,
    _classify_darknet_build_failure,
    _configured_vswhere_path as _darknet_configured_vswhere_path,
    _default_dotnet_msbuild_paths as _darknet_default_dotnet_msbuild_paths,
    _default_visual_studio_msbuild_paths as _darknet_default_visual_studio_msbuild_paths,
    _detect_latest_platform_toolset as _darknet_detect_latest_platform_toolset,
    _detect_latest_windows_sdk_version as _darknet_detect_latest_windows_sdk_version,
    _msbuild_has_cpp_targets as _darknet_msbuild_has_cpp_targets,
    _query_vswhere_msbuild_paths as _darknet_query_vswhere_msbuild_paths,
    _resolve_darknet_msbuild as _darknet_resolve_darknet_msbuild,
    _retarget_darknet_platform_toolset as _darknet_retarget_darknet_platform_toolset,
    _retarget_darknet_windows_sdk as _darknet_retarget_darknet_windows_sdk,
)


def _config_get(config, key: str, default: str = "") -> str:
    if config is None:
        return default
    getter = getattr(config, "get", None)
    if callable(getter):
        value = getter(key, default)
        return default if value in (None, "") else str(value)
    return default


def _configured_export_python(
    family: str,
    config=None,
    project_root: str | Path | None = None,
) -> str:
    key = _EXPORT_PYTHON_CONFIG_KEY_MAP.get(family, "")
    env_key = _EXPORT_PYTHON_ENV_KEY_MAP.get(family, "")
    cfg_value = _config_get(config, key, "").strip() if key else ""
    env_value = os.environ.get(env_key, "").strip() if env_key else ""
    candidate = cfg_value or env_value
    if not candidate:
        return ""
    path = resolve_configured_path(candidate, config=config, project_root=project_root)
    return str(path.resolve()) if path.exists() else candidate


def _configured_runtime_python(
    family: str,
    config=None,
    project_root: str | Path | None = None,
) -> str:
    key = _RUNTIME_PYTHON_CONFIG_KEY_MAP.get(family, "")
    env_key = _RUNTIME_PYTHON_ENV_KEY_MAP.get(family, "")
    cfg_value = _config_get(config, key, "").strip() if key else ""
    env_value = os.environ.get(env_key, "").strip() if env_key else ""
    candidate = cfg_value or env_value
    if not candidate:
        return ""
    path = resolve_configured_path(candidate, config=config, project_root=project_root)
    return str(path.resolve()) if path.exists() else candidate


def _configured_runtime_python_probe_timeout(
    family: str,
    config=None,
) -> float | None:
    key = _RUNTIME_PYTHON_PROBE_TIMEOUT_CONFIG_KEY_MAP.get(family, "")
    env_key = _RUNTIME_PYTHON_PROBE_TIMEOUT_ENV_KEY_MAP.get(family, "")
    cfg_value = _config_get(config, key, "").strip() if key else ""
    env_value = os.environ.get(env_key, "").strip() if env_key else ""
    raw_value = cfg_value or env_value
    if not raw_value:
        return None
    timeout_sec = float(raw_value)
    if timeout_sec <= 0:
        raise ValueError(f"{key or env_key} 必须大于 0。")
    return timeout_sec


def _candidate_roots(
    family: str,
    config=None,
    project_root: str | Path | None = None,
) -> list[Path]:
    candidates: list[Path] = []
    env_value = os.environ.get(_ENV_KEY_MAP[family], "").strip()
    cfg_value = _config_get(config, _CONFIG_KEY_MAP[family], "").strip()
    for raw in (cfg_value, env_value):
        for item in split_config_path_list(raw):
            candidates.append(resolve_configured_path(item, config=config, project_root=project_root))

    family_token = family.replace("_", "")
    aliases = (family_token,) if family_token != family else ()
    candidates.extend(
        build_runtime_root_candidates(
            family,
            config=config,
            config_search_key="ecosystem_runtime.search_roots",
            env_search_key="YOLO_ECOSYSTEM_RUNTIME_SEARCH_ROOTS",
            default_parent_dirs=("ecosystem_runtimes",),
            aliases=aliases,
            project_root=project_root,
        )
    )
    return unique_paths(candidates)


def _resolve_entry(root: Path, family: str, mode: str) -> str:
    for relative in _SCRIPT_CANDIDATES[family][mode]:
        candidate = root / relative
        if candidate.exists():
            return str(candidate)
    return ""


def _missing_python_dependency_note(family: str) -> str:
    if family == "ppyoloe" and find_spec("paddle") is None:
        return "当前环境缺少 paddle 包，PP-YOLOE runtime 还不能真正执行训练/验证。"
    return ""


def _candidate_msbuild_paths() -> list[Path]:
    return _darknet_candidate_msbuild_paths(which=shutil.which)


def _configured_vswhere_path() -> Path | None:
    return _darknet_configured_vswhere_path()


def _query_vswhere_msbuild_paths(vswhere: Path) -> list[Path]:
    return _darknet_query_vswhere_msbuild_paths(vswhere)


def _default_visual_studio_msbuild_paths() -> list[Path]:
    return _darknet_default_visual_studio_msbuild_paths()


def _default_dotnet_msbuild_paths() -> list[Path]:
    return _darknet_default_dotnet_msbuild_paths()


def _msbuild_has_cpp_targets(msbuild_path: Path) -> bool:
    return _darknet_msbuild_has_cpp_targets(msbuild_path)


def _resolve_darknet_msbuild() -> tuple[Path | None, bool]:
    return _darknet_resolve_darknet_msbuild(which=shutil.which)


def _candidate_windows_sdk_include_roots() -> list[Path]:
    return _darknet_candidate_windows_sdk_include_roots()


def _detect_latest_windows_sdk_version() -> str:
    return _darknet_detect_latest_windows_sdk_version()


def _detect_latest_platform_toolset(msbuild_path: Path) -> str:
    return _darknet_detect_latest_platform_toolset(msbuild_path)


def _retarget_darknet_windows_sdk(
    target: Path,
    *,
    on_step: Callable[[str], None] | None = None,
) -> str:
    return _darknet_retarget_darknet_windows_sdk(
        target,
        latest_sdk=_detect_latest_windows_sdk_version(),
        on_step=on_step,
    )


def _retarget_darknet_platform_toolset(
    target: Path,
    msbuild_path: Path,
    *,
    on_step: Callable[[str], None] | None = None,
) -> str:
    return _darknet_retarget_darknet_platform_toolset(
        target,
        latest_toolset=_detect_latest_platform_toolset(msbuild_path),
        on_step=on_step,
    )


def _ensure_darknet_binary(
    target: Path,
    family: str,
    *,
    on_step: Callable[[str], None] | None = None,
) -> tuple[bool, str]:
    existing = _resolve_entry(target, family, "train")
    if existing:
        return True, f"已发现现成的 darknet.exe：{existing}"

    project_file = target / "build" / "darknet" / "darknet_no_gpu.vcxproj"
    if not project_file.exists():
        return False, "未找到 Darknet Windows 工程文件，当前无法自动生成 darknet.exe。"

    msbuild_path, has_cpp_targets = _resolve_darknet_msbuild()
    if msbuild_path is None:
        return False, "当前机器未找到可用的 MSBuild，无法自动构建 darknet.exe。"
    if not has_cpp_targets:
        return False, (
            f"已找到 MSBuild（{msbuild_path}），但当前机器缺少 Visual C++ Build Tools / C++ MSBuild targets，"
            "暂时还无法自动构建 darknet.exe。"
        )

    _patch_darknet_no_gpu_project_for_headless_build(target, on_step=on_step)
    build_command = [
        str(msbuild_path),
        str(project_file),
        "/p:Configuration=Release",
        "/p:Platform=x64",
        "/m",
    ]
    if on_step is not None:
        on_step("开始尝试自动构建 Darknet no-GPU 可执行文件。")
    try:
        _run_capture_command(build_command, cwd=project_file.parent, on_step=on_step)
    except subprocess.CalledProcessError as exc:
        output = f"{exc.stdout or ''}\n{exc.stderr or ''}".strip()
        if "msb8036" in output.lower() or "windows sdk" in output.lower():
            retargeted_sdk = _retarget_darknet_windows_sdk(target, on_step=on_step)
            if retargeted_sdk:
                try:
                    _run_capture_command(build_command, cwd=project_file.parent, on_step=on_step)
                except subprocess.CalledProcessError as retry_exc:
                    retry_output = f"{retry_exc.stdout or ''}\n{retry_exc.stderr or ''}".strip()
                    return False, _classify_darknet_build_failure(retry_output)
                built_after_retarget = _resolve_entry(target, family, "train")
                if built_after_retarget:
                    return True, f"已自动重定向到 Windows SDK {retargeted_sdk} 并构建出 darknet.exe：{built_after_retarget}"
                output = ""
        if "msb8020" in output.lower() or "platformtoolset" in output.lower() or "v140" in output.lower():
            retargeted_toolset = _retarget_darknet_platform_toolset(target, msbuild_path, on_step=on_step)
            if retargeted_toolset:
                try:
                    _run_capture_command(build_command, cwd=project_file.parent, on_step=on_step)
                except subprocess.CalledProcessError as retry_exc:
                    retry_output = f"{retry_exc.stdout or ''}\n{retry_exc.stderr or ''}".strip()
                    return False, _classify_darknet_build_failure(retry_output)
                built_after_retarget = _resolve_entry(target, family, "train")
                if built_after_retarget:
                    return True, f"已自动重定向到 PlatformToolset {retargeted_toolset} 并构建出 darknet.exe：{built_after_retarget}"
        return False, _classify_darknet_build_failure(output)

    built = _resolve_entry(target, family, "train")
    if built:
        return True, f"已自动构建出 darknet.exe：{built}"
    return False, "Darknet 构建命令已执行，但仍未找到可用的 darknet.exe。"


def discover_ecosystem_runtime(
    family: str,
    config=None,
    project_root: str | Path | None = None,
) -> EcosystemRuntimeInfo:
    family = str(family or "").strip().lower()
    if family not in EXTERNAL_YOLO_FAMILIES:
        raise ValueError(f"不支持的 YOLO 外部生态家族：{family}")

    display_name = _DISPLAY_NAME_MAP[family]
    export_python = _configured_export_python(family, config=config, project_root=project_root)
    runtime_python = _configured_runtime_python(family, config=config, project_root=project_root)
    runtime_python_issue = ""
    if family == "yolo_nas":
        python_executable = runtime_python or sys.executable
        if runtime_python:
            package_available, runtime_python_issue = probe_python_module(
                python_executable,
                "super_gradients",
                timeout_sec=_configured_runtime_python_probe_timeout(family, config=config),
            )
        else:
            package_available = find_spec("super_gradients") is not None
        if package_available:
            preferred_root = next(
                (
                    root
                    for root in _candidate_roots(family, config=config, project_root=project_root)
                    if root.exists() and root.is_dir()
                ),
                Path.cwd(),
            )
            return EcosystemRuntimeInfo(
                family=family,
                display_name=display_name,
                root_dir=str(preferred_root.resolve()),
                train_entry=_YOLONAS_PYTHON_ENTRIES["train"],
                val_entry=_YOLONAS_PYTHON_ENTRIES["val"],
                export_python=export_python,
                python_executable=python_executable,
                available=True,
                discovery_notes=[
                    f"检测到 super-gradients Python 包，可作为 YOLO-NAS 生态入口：{python_executable}"
                ],
            )

    for root in _candidate_roots(family, config=config, project_root=project_root):
        if not root.exists() or not root.is_dir():
            continue
        if family == "yolor":
            _patch_yolor_runtime_compatibility(root)
        train_entry = _resolve_entry(root, family, "train")
        val_entry = _resolve_entry(root, family, "val")
        if family in {"yolov3", "yolov4"} and not train_entry and not val_entry:
            build_root = root / "build" / "darknet"
            if build_root.exists():
                msbuild_path, has_cpp_targets = _resolve_darknet_msbuild()
                if msbuild_path is None:
                    missing_reason = f"已检测到 {display_name} 官方源码目录，但当前机器未找到可用的 MSBuild，" "因此还不能自动生成 darknet.exe。"
                    notes = ["源码已存在，但当前机器缺少 MSBuild。"]
                elif not has_cpp_targets:
                    missing_reason = (
                        f"已检测到 {display_name} 官方源码目录，但当前机器缺少 Visual C++ Build Tools / C++ MSBuild targets，"
                        "因此还不能自动生成 darknet.exe。"
                    )
                    notes = ["源码已存在，但当前机器缺少 C++ Build Tools。"]
                else:
                    missing_reason = f"已检测到 {display_name} 官方源码目录，但还没有可执行的 Darknet 二进制。" "可通过统一安装流程自动尝试构建 darknet.exe。"
                    notes = [f"源码已存在，且检测到可用 MSBuild：{msbuild_path}。"]
                return EcosystemRuntimeInfo(
                    family=family,
                    display_name=display_name,
                    root_dir=str(root),
                    export_python=export_python,
                    available=False,
                    missing_reason=missing_reason,
                    discovery_notes=notes,
                )
        if train_entry or val_entry:
            notes = []
            if family in {"yolov3", "yolov4"}:
                notes.append("Darknet 家族通常需要 data/cfg/weights 三元组配合运行。")
            if not train_entry:
                notes.append("未找到训练入口。")
            if not val_entry:
                notes.append("未找到验证入口。")
            dependency_note = _missing_python_dependency_note(family)
            if dependency_note:
                return EcosystemRuntimeInfo(
                    family=family,
                    display_name=display_name,
                    root_dir=str(root),
                    train_entry=train_entry,
                    val_entry=val_entry,
                    export_python=export_python,
                    available=False,
                    missing_reason=dependency_note,
                    discovery_notes=notes,
                )
            return EcosystemRuntimeInfo(
                family=family,
                display_name=display_name,
                root_dir=str(root),
                train_entry=train_entry,
                val_entry=val_entry,
                export_python=export_python,
                available=True,
                discovery_notes=notes,
            )

    cfg_hint = _config_get(config, _CONFIG_KEY_MAP[family], "").strip()
    env_hint = os.environ.get(_ENV_KEY_MAP[family], "").strip()
    hint_parts = []
    if cfg_hint:
        hint_parts.append(f"设置项已配置：{cfg_hint}")
    if env_hint:
        hint_parts.append(f"环境变量 {_ENV_KEY_MAP[family]}={env_hint}")
    if runtime_python_issue:
        hint_parts.append(runtime_python_issue)
    extra_hint = "；".join(hint_parts)
    message = f"未找到 {display_name} runtime。" "请在设置页填写对应官方源码目录，后续才能接入该生态模型。"
    if extra_hint:
        message = f"{message} 当前线索：{extra_hint}"
    return EcosystemRuntimeInfo(
        family=family,
        display_name=display_name,
        export_python=export_python,
        python_executable=runtime_python,
        missing_reason=message,
    )

def _install_ppyoloe_requirements(
    target: Path,
    *,
    on_step: Callable[[str], None] | None = None,
) -> None:
    for package_name in _PPYOLOE_REQUIREMENT_PACKAGES:
        module_name = _PPYOLOE_MODULE_CHECKS.get(package_name, package_name)
        if find_spec(module_name) is not None:
            if on_step is not None:
                on_step(f"复用已有依赖：{package_name}")
            continue
        pip_command = [sys.executable, "-m", "pip", "install", package_name]
        _run_capture_command(pip_command, cwd=target, on_step=on_step)


def install_ecosystem_runtime(
    family: str,
    *,
    config=None,
    project_root: str | Path | None = None,
    install_root: str | Path | None = None,
    on_step: Callable[[str], None] | None = None,
    install_requirements: bool = False,
) -> EcosystemRuntimeInstallResult:
    family = str(family or "").strip().lower()
    if family not in EXTERNAL_YOLO_FAMILIES:
        raise ValueError(f"不支持的 YOLO 外部生态家族：{family}")

    display_name = _DISPLAY_NAME_MAP[family]
    repo_url = _REPO_URL_MAP[family]
    base_root = (
        resolve_configured_path(install_root, project_root=project_root)
        if install_root
        else _default_install_root(project_root)
    )
    target = base_root / family
    base_root.mkdir(parents=True, exist_ok=True)
    command_log: list[str] = []

    def _record(message: str) -> None:
        command_log.append(message)
        if on_step is not None:
            on_step(message)

    if family == "yolo_nas":
        runtime_python = _configured_runtime_python(family, config=config, project_root=project_root) or sys.executable
        if runtime_python == sys.executable:
            package_available = find_spec("super_gradients") is not None
        else:
            package_available, _probe_note = probe_python_module(
                runtime_python,
                "super_gradients",
                timeout_sec=_configured_runtime_python_probe_timeout(family, config=config),
            )
        if not package_available:
            _record("未检测到 super-gradients，开始克隆官方仓库。")
        else:
            _record(f"已在 {runtime_python} 检测到 super-gradients Python 包，直接复用。")

    git_bin = shutil.which("git")
    if not git_bin and not target.exists():
        return EcosystemRuntimeInstallResult(
            family=family,
            display_name=display_name,
            success=False,
            root_dir=str(target),
            repo_url=repo_url,
            message="未找到 git，无法自动拉取官方 runtime。",
            command_log=command_log,
        )

    if not target.exists():
        clone_command = ["git", "clone", "--depth", "1", repo_url, str(target)]
        _record("开始克隆官方仓库。")
        _run_capture_command(clone_command, cwd=base_root, on_step=on_step)
    else:
        _record("检测到本地目录已存在，跳过克隆。")

    if family == "ppyoloe":
        _patch_ppyoloe_runtime_compatibility(target, on_step=on_step)
    if family == "yolor":
        _patch_yolor_runtime_compatibility(target, on_step=on_step)
    if family == "yolo_nas":
        _patch_yolo_nas_runtime_compatibility(target, on_step=on_step)
    darknet_build_message = ""
    if family in {"yolov3", "yolov4"}:
        build_ok, darknet_build_message = _ensure_darknet_binary(target, family, on_step=on_step)
        if darknet_build_message:
            _record(darknet_build_message)
        if not build_ok:
            _persist_runtime_dir(family, str(target), config=config, project_root=project_root)
            return EcosystemRuntimeInstallResult(
                family=family,
                display_name=display_name,
                success=False,
                root_dir=str(target),
                repo_url=repo_url,
                message=darknet_build_message,
                command_log=command_log,
                runtime_ready=False,
            )

    if family == "yolo_nas":
        pip_command = [runtime_python, "-m", "pip", "install", "-e", str(target)]
        _record("开始安装 YOLO-NAS(super-gradients) 可编辑运行时。")
        _run_capture_command(pip_command, cwd=target, on_step=on_step)
        importlib.invalidate_caches()

    if install_requirements:
        requirements = target / "requirements.txt"
        if family == "ppyoloe":
            _record("开始检查 PP-YOLOE 运行依赖。")
            _install_ppyoloe_requirements(target, on_step=on_step)
            if requirements.exists():
                pip_command = [sys.executable, "-m", "pip", "install", "-r", str(requirements)]
                _record("开始安装 PaddleDetection requirements.txt 依赖。")
                _run_capture_command(pip_command, cwd=target, on_step=on_step)
        elif requirements.exists():
            pip_command = [sys.executable, "-m", "pip", "install", "-r", str(requirements)]
            _record("开始安装 requirements.txt 依赖。")
            _run_capture_command(pip_command, cwd=target, on_step=on_step)
        elif family == "yolo_nas":
            pip_command = [runtime_python, "-m", "pip", "install", "-e", str(target)]
            _record("开始安装 super-gradients 本地可编辑包。")
            _run_capture_command(pip_command, cwd=target, on_step=on_step)
            importlib.invalidate_caches()

    _persist_runtime_dir(family, str(target), config=config, project_root=project_root)
    runtime = discover_ecosystem_runtime(family, config=config, project_root=project_root)
    success = runtime.available
    return EcosystemRuntimeInstallResult(
        family=family,
        display_name=display_name,
        success=success,
        root_dir=str(target),
        repo_url=repo_url,
        message="安装完成" if success else runtime.describe(),
        command_log=command_log,
        runtime_ready=success,
    )


def install_all_ecosystem_runtimes(
    *,
    config=None,
    project_root: str | Path | None = None,
    install_root: str | Path | None = None,
    on_step: Callable[[str], None] | None = None,
    install_requirements: bool = False,
) -> list[EcosystemRuntimeInstallResult]:
    results = []
    for family in EXTERNAL_YOLO_FAMILIES:
        results.append(
            install_ecosystem_runtime(
                family,
                config=config,
                project_root=project_root,
                install_root=install_root,
                on_step=on_step,
                install_requirements=install_requirements,
            )
        )
    return results


def list_ecosystem_runtimes(
    *,
    config=None,
    project_root: str | Path | None = None,
) -> list[EcosystemRuntimeInfo]:
    return [
        discover_ecosystem_runtime(
            family,
            config=config,
            project_root=project_root,
        )
        for family in EXTERNAL_YOLO_FAMILIES
    ]


__all__ = [
    "EXTERNAL_YOLO_FAMILIES",
    "EcosystemRuntimeInfo",
    "EcosystemRuntimeInstallResult",
    "discover_ecosystem_runtime",
    "install_all_ecosystem_runtimes",
    "install_ecosystem_runtime",
    "list_ecosystem_runtimes",
]
