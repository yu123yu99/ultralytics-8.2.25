#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime, device, and Python environment helpers for YOLO ecosystem bridges."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import os
import subprocess
import sys

from yolov8.utils.common.process_utils import prepare_subprocess_command
from yolov8.utils.common.path import get_path_helper
from yolov8.utils.yolo_ecosystem_runtime import EcosystemRuntimeInfo


def _normalize_device(device: str) -> str:
    raw = str(device or "cpu").strip().lower()
    if raw == "auto":
        try:
            import torch

            return "0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    if raw.startswith("cuda:"):
        return raw.split(":", 1)[1]
    return raw


def _ecosystem_project_dir(kind: str) -> str:
    output_kind = str(kind).strip().lower()
    if output_kind not in {"train", "val", "predict"}:
        raise ValueError(f"Unsupported ecosystem output kind: {kind!r}")
    return str(get_path_helper().get_output_root(create=False) / output_kind)


def _ecosystem_run_name(weights: str | Path, suffix: str) -> str:
    return f"{Path(str(weights)).stem}_{suffix}"


def _resolve_runtime_relative(runtime: EcosystemRuntimeInfo, relative: str) -> str:
    if not runtime.root_dir or runtime.root_dir.startswith("python-package:"):
        return ""
    candidate = Path(runtime.root_dir) / relative
    return str(candidate.resolve()) if candidate.exists() else ""


def _resolve_yolox_visible_devices(device: str) -> tuple[str, int]:
    normalized = _normalize_device(device)
    if normalized in {"", "cpu", "-1"}:
        raise RuntimeError("YOLOX 统一桥接当前需要 CUDA 设备，CPU 训练/验证暂未接入。")
    devices = [item.strip() for item in normalized.split(",") if item.strip()]
    if not devices:
        raise RuntimeError("YOLOX 统一桥接未能解析有效的 CUDA 设备。")
    return ",".join(devices), len(devices)


def _resolve_paddle_visible_devices(device: str) -> tuple[str, bool]:
    normalized = _normalize_device(device)
    if normalized in {"", "cpu", "-1"}:
        return "", False
    devices = [item.strip() for item in normalized.split(",") if item.strip()]
    if not devices:
        return "", False
    return ",".join(devices), True


def _resolve_yolo_nas_visible_devices(device: str) -> tuple[str, bool]:
    normalized = _normalize_device(device)
    if normalized in {"", "cpu", "-1"}:
        return "", False
    devices = [item.strip() for item in normalized.split(",") if item.strip()]
    if not devices:
        return "", False
    return ",".join(devices), True


def _probe_python_path(python_executable: str | Path | None = None) -> Path:
    candidate = Path(str(python_executable or sys.executable)).expanduser()
    return candidate.resolve()


def _python_env_root(python_executable: str | Path | None = None) -> Path:
    return _probe_python_path(python_executable).parent


def _python_dll_search_dirs(python_executable: str | Path | None = None) -> list[Path]:
    env_root = _python_env_root(python_executable)
    candidates = [
        env_root / "Library" / "bin",
        env_root / "DLLs",
        env_root / "Lib" / "site-packages" / "paddle" / "libs",
        env_root / "Lib" / "site-packages" / "paddle" / "base",
        env_root / "Lib" / "site-packages" / "paddle2onnx",
    ]
    return [candidate for candidate in candidates if candidate.exists()]


def _resolve_paddle2onnx_native_module(
    python_executable: str | Path | None = None,
) -> Path:
    package_dir = _python_env_root(python_executable) / "Lib" / "site-packages" / "paddle2onnx"
    matches = sorted(package_dir.glob("paddle2onnx_cpp2py_export*.pyd"))
    return matches[0] if matches else package_dir / "paddle2onnx_cpp2py_export.cp310-win_amd64.pyd"


def _read_pe_exports(path: Path) -> set[str]:
    try:
        import pefile
    except Exception:
        return set()

    pe = pefile.PE(str(path))
    names: set[str] = set()
    if hasattr(pe, "DIRECTORY_ENTRY_EXPORT"):
        for symbol in pe.DIRECTORY_ENTRY_EXPORT.symbols:
            if symbol.name:
                names.add(symbol.name.decode("utf-8", "ignore"))
    return names


def _build_paddle2onnx_abi_reason(python_executable: str | Path | None = None) -> str:
    try:
        import pefile
    except Exception:
        return ""

    env_root = _python_env_root(python_executable)
    native_module = _resolve_paddle2onnx_native_module(python_executable)
    libpaddle = env_root / "Lib" / "site-packages" / "paddle" / "base" / "libpaddle.pyd"
    if not native_module.exists() or not libpaddle.exists():
        return ""

    try:
        pe = pefile.PE(str(native_module))
    except Exception:
        return ""

    libpaddle_exports = _read_pe_exports(libpaddle)
    if not libpaddle_exports:
        return ""

    missing_symbols: list[str] = []
    for entry in getattr(pe, "DIRECTORY_ENTRY_IMPORT", []):
        dll_name = entry.dll.decode("utf-8", "ignore").lower()
        if dll_name != "libpaddle.pyd":
            continue
        for imported in entry.imports:
            if imported.name is None:
                continue
            name = imported.name.decode("utf-8", "ignore")
            if name not in libpaddle_exports:
                missing_symbols.append(name)

    if not missing_symbols:
        return ""

    sample = ", ".join(missing_symbols[:3])
    python_path = _probe_python_path(python_executable)
    return (
        "当前环境中的 paddle2onnx 与 paddle 动态库 ABI 不兼容，"
        f"缺少 {len(missing_symbols)} 个 libpaddle 导出符号，"
        f"例如：{sample}。"
        f"建议为 PP-YOLOE 单独配置兼容的导出 Python 解释器：{python_path}"
    )


@lru_cache(maxsize=8)
def _probe_paddle2onnx_runtime(python_executable: str | Path | None = None) -> tuple[bool, str]:
    probe_python = _probe_python_path(python_executable)
    search_dirs = _python_dll_search_dirs(probe_python)
    native_module = _resolve_paddle2onnx_native_module(probe_python)
    if not native_module.exists():
        return False, f"当前环境缺少 paddle2onnx 的 Windows 动态库，无法执行 PP-YOLOE ONNX 导出：{probe_python}"

    env = os.environ.copy()
    if search_dirs:
        env["PATH"] = os.pathsep.join(str(directory) for directory in search_dirs) + os.pathsep + env.get("PATH", "")

    probe_script = "\n".join(
        [
            "import os",
            "import sys",
            "from pathlib import Path",
            f"DLL_DIRS = {repr([str(directory) for directory in search_dirs])}",
            "for dll_dir in DLL_DIRS:",
            "    if not dll_dir:",
            "        continue",
            "    os.environ['PATH'] = dll_dir + os.pathsep + os.environ.get('PATH', '')",
            "    if hasattr(os, 'add_dll_directory'):",
            "        try:",
            "            os.add_dll_directory(dll_dir)",
            "        except OSError:",
            "            pass",
            "try:",
            "    import paddle2onnx",
            "    print('P2O_OK')",
            "except Exception as exc:",
            "    print(f'P2O_ERR:{exc}')",
            "    raise",
        ]
    )
    try:
        command = prepare_subprocess_command(
            (str(probe_python), "-c", probe_script)
        )
        result = subprocess.run(  # noqa: S603 - executable resolved above
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=20,
            check=False,
        )
    except Exception as exc:  # pragma: no cover - subprocess failure
        return False, f"当前环境无法完成 paddle2onnx 预检，PP-YOLOE ONNX 导出暂时不可用。原始错误：{exc}"

    combined_output = "\n".join(
        part.strip() for part in (result.stdout or "", result.stderr or "") if part and part.strip()
    )
    if result.returncode == 0 and "P2O_OK" in combined_output:
        return True, ""

    detail = ""
    for line in reversed([line.strip() for line in combined_output.splitlines() if line.strip()]):
        if "P2O_ERR:" in line:
            detail = line.split("P2O_ERR:", 1)[1].strip()
            break
        if not detail:
            detail = line
    if not detail:
        detail = f"退出码 {result.returncode}"
    abi_reason = _build_paddle2onnx_abi_reason(probe_python)
    if abi_reason:
        return False, abi_reason
    return False, f"当前环境中的 paddle2onnx 动态库不可用，PP-YOLOE ONNX 导出暂时无法执行。原始错误：{detail}"


__all__ = [
    "_build_paddle2onnx_abi_reason",
    "_ecosystem_project_dir",
    "_ecosystem_run_name",
    "_normalize_device",
    "_probe_paddle2onnx_runtime",
    "_probe_python_path",
    "_python_dll_search_dirs",
    "_python_env_root",
    "_read_pe_exports",
    "_resolve_paddle2onnx_native_module",
    "_resolve_paddle_visible_devices",
    "_resolve_runtime_relative",
    "_resolve_yolo_nas_visible_devices",
    "_resolve_yolox_visible_devices",
]
