#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Process execution and output normalization helpers for YOLO ecosystem bridges."""
from __future__ import annotations

from pathlib import Path
from typing import Callable
import json
import os
import shutil
import subprocess

from yolov8.adapters.yolo_ecosystem_bridge_runtime_helpers import (
    _python_dll_search_dirs,
    _resolve_paddle_visible_devices,
    _resolve_yolo_nas_visible_devices,
    _resolve_yolox_visible_devices,
)
from yolov8.adapters.yolo_ecosystem_bridge_variants import (
    _resolve_ppyoloe_export_python,
    _resolve_yolo_nas_variant,
    _resolve_yolox_variant,
)
from yolov8.utils.yolo_ecosystem_runtime import EcosystemRuntimeInfo


def _resolve_yolox_variant_from_save_dir(save_dir_path: Path) -> str:
    exp_files = sorted(
        [path for path in save_dir_path.glob("yolox_*_custom_exp.py") if path.is_file()],
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    for exp_file in exp_files:
        resolved = _resolve_yolox_variant(exp_file.stem)
        if resolved:
            return resolved
    return ""


def _resolve_yolo_nas_variant_from_save_dir(save_dir_path: Path) -> str:
    runtime_scripts = sorted(
        [path for path in save_dir_path.glob("yolo_nas_*_runtime.py") if path.is_file()],
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    for script_path in runtime_scripts:
        stem = script_path.stem
        for suffix in ("_train_runtime", "_val_runtime"):
            if stem.endswith(suffix):
                candidate = stem[: -len(suffix)]
                resolved = _resolve_yolo_nas_variant(candidate)
                if resolved:
                    return resolved
    return ""


def _ecosystem_env_overrides(
    family: str,
    device: str,
    runtime: EcosystemRuntimeInfo | None = None,
) -> dict[str, str]:
    normalized_family = str(family or "").strip().lower()
    if normalized_family == "yolox":
        visible_devices, _device_count = _resolve_yolox_visible_devices(device)
        return {"CUDA_VISIBLE_DEVICES": visible_devices}
    if normalized_family == "yolo_nas":
        visible_devices, use_gpu = _resolve_yolo_nas_visible_devices(device)
        return {"CUDA_VISIBLE_DEVICES": visible_devices} if use_gpu else {"CUDA_VISIBLE_DEVICES": ""}
    if normalized_family == "ppyoloe":
        visible_devices, use_gpu = _resolve_paddle_visible_devices(device)
        env = {"CUDA_VISIBLE_DEVICES": visible_devices} if use_gpu else {"CUDA_VISIBLE_DEVICES": ""}
        dll_dirs = _python_dll_search_dirs(_resolve_ppyoloe_export_python(runtime) if runtime else None)
        if dll_dirs:
            env["PATH"] = os.pathsep.join(str(path) for path in dll_dirs) + os.pathsep + os.environ.get("PATH", "")
        return env
    return {}


def _run_streaming_subprocess(
    command: list[str],
    *,
    cwd: str,
    on_line: Callable[[str], None] | None = None,
    stop_check: Callable[[], bool] | None = None,
    env_overrides: dict[str, str] | None = None,
) -> str:
    env = os.environ.copy()
    existing_path = env.get("PYTHONPATH", "").strip()
    env["PYTHONPATH"] = cwd if not existing_path else f"{cwd}{os.pathsep}{existing_path}"
    env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    if env_overrides:
        env.update({key: str(value) for key, value in env_overrides.items() if value not in (None, "")})
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    captured: list[str] = []
    try:
        assert process.stdout is not None
        for raw_line in process.stdout:
            if stop_check is not None and stop_check():
                process.terminate()
                raise RuntimeError("训练/验证已被用户中止")
            line = raw_line.rstrip("\n")
            captured.append(line)
            if on_line is not None:
                on_line(line)
        return_code = process.wait()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    output = "\n".join(captured)
    if return_code != 0:
        raise RuntimeError(output or f"外部生态 runtime 进程退出码异常：{return_code}")
    return output


def _copy_if_exists(source: Path, target: Path) -> None:
    if source.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)


def _normalize_external_training_outputs(family: str, save_dir: str) -> None:
    normalized_family = str(family or "").strip().lower()
    save_dir_path = Path(save_dir)
    weights_dir = save_dir_path / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    if normalized_family == "yolox":
        candidates = [
            ("best_ckpt.pth", "best.pth"),
            ("latest_ckpt.pth", "last.pth"),
            ("last_epoch_ckpt.pth", "last.pth"),
        ]
        for source_name, target_name in candidates:
            _copy_if_exists(save_dir_path / source_name, weights_dir / target_name)
        variant = _resolve_yolox_variant(str(save_dir_path))
        if not variant:
            variant = _resolve_yolox_variant_from_save_dir(save_dir_path)
        if variant:
            metadata = json.dumps({"family": "yolox", "variant": variant}, ensure_ascii=False, indent=2)
            for target_name in ("best.pth", "last.pth"):
                (weights_dir / f"{target_name}.bridge.json").write_text(metadata, encoding="utf-8")
        return

    if normalized_family == "yolo_nas":
        source_files = sorted(
            [path for path in save_dir_path.rglob("*.pth") if path.is_file()],
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
        if not source_files:
            return
        best_source = next((item for item in source_files if item.name == "ckpt_best.pth"), None)
        last_source = next((item for item in source_files if item.name == "ckpt_latest.pth"), None)
        fallback_source = source_files[0]
        _copy_if_exists(best_source or fallback_source, weights_dir / "best.pth")
        _copy_if_exists(last_source or best_source or fallback_source, weights_dir / "last.pth")
        variant = _resolve_yolo_nas_variant(str(best_source or last_source or fallback_source))
        if not variant:
            variant = _resolve_yolo_nas_variant_from_save_dir(save_dir_path)
        if variant:
            metadata = json.dumps({"family": "yolo_nas", "variant": variant}, ensure_ascii=False, indent=2)
            for target_name in ("best.pth", "last.pth"):
                (weights_dir / f"{target_name}.bridge.json").write_text(metadata, encoding="utf-8")
        return

    if normalized_family == "ppyoloe":
        candidates = [
            (save_dir_path / "best_model" / "model.pdparams", weights_dir / "best.pdparams"),
            (save_dir_path / "best_model.pdparams", weights_dir / "best.pdparams"),
            (save_dir_path / "model_final" / "model.pdparams", weights_dir / "last.pdparams"),
            (save_dir_path / "model_final.pdparams", weights_dir / "last.pdparams"),
        ]
        for source_path, target_path in candidates:
            _copy_if_exists(source_path, target_path)
        return

    if normalized_family in {"yolov3", "yolov4"}:
        source_files = sorted(
            [path for path in weights_dir.glob("*.weights") if path.is_file()],
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
        best_source = next((item for item in source_files if "best" in item.stem.lower()), None)
        last_source = next((item for item in source_files if "last" in item.stem.lower()), None)
        final_source = next((item for item in source_files if "final" in item.stem.lower()), None)
        _copy_if_exists(best_source or final_source or (source_files[0] if source_files else weights_dir / "__missing__.weights"), weights_dir / "best.weights")
        _copy_if_exists(last_source or final_source or (source_files[0] if source_files else weights_dir / "__missing__.weights"), weights_dir / "last.weights")


__all__ = [
    "_copy_if_exists",
    "_ecosystem_env_overrides",
    "_normalize_external_training_outputs",
    "_resolve_yolo_nas_variant_from_save_dir",
    "_resolve_yolox_variant_from_save_dir",
    "_run_streaming_subprocess",
]
