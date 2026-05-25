#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility patch helpers for external YOLO ecosystem runtimes."""
from __future__ import annotations

from pathlib import Path
import os
import re
from typing import Callable

def _patch_darknet_no_gpu_project_for_headless_build(
    target: Path,
    *,
    on_step: Callable[[str], None] | None = None,
) -> bool:
    project_file = target / "build" / "darknet" / "darknet_no_gpu.vcxproj"
    if not project_file.exists():
        return False

    original = project_file.read_text(encoding="utf-8")
    patched = original.replace("OPENCV;", "")
    patched = patched.replace("..\\..\\src\\getopt.c", "..\\..\\3rdparty\\getopt\\getopt.c")
    patched = patched.replace("$(OPENCV_DIR)\\include;", "")
    patched = patched.replace("$(OPENCV_DIR)\\x64\\vc15\\lib;", "")
    patched = patched.replace("$(OPENCV_DIR)\\x64\\vc14\\lib;", "")
    for legacy_opencv_entry in _legacy_opencv_project_entries():
        patched = patched.replace(legacy_opencv_entry, "")
    if "..\\..\\3rdparty\\getopt;" not in patched:
        patched = patched.replace(
            "..\\..\\3rdparty\\pthreads\\include;%(AdditionalIncludeDirectories)",
            "..\\..\\3rdparty\\pthreads\\include;..\\..\\3rdparty\\getopt;%(AdditionalIncludeDirectories)",
        )
        patched = patched.replace(
            "..\\..\\3rdparty\\include;%(AdditionalIncludeDirectories);",
            "..\\..\\3rdparty\\include;..\\..\\3rdparty\\getopt;%(AdditionalIncludeDirectories);",
        )
    if patched == original:
        return False

    project_file.write_text(patched, encoding="utf-8")
    if on_step is not None:
        on_step("已为 darknet_no_gpu 工程关闭 OpenCV 依赖，尝试走无界面构建。")
    return True


def _legacy_opencv_project_entries() -> tuple[str, ...]:
    system_drive = os.environ.get("SystemDrive", "").strip().rstrip("\\/")
    if not system_drive:
        return ()
    opencv_build_root = f"{system_drive}\\opencv_3.0\\opencv\\build"
    return (
        f"{opencv_build_root}\\include;",
        f"{opencv_build_root}\\x64\\vc14\\lib;",
    )

def _patch_ppyoloe_runtime_compatibility(
    target: Path,
    *,
    on_step: Callable[[str], None] | None = None,
) -> None:
    architecture_file = target / "ppdet" / "modeling" / "architectures" / "ppyoloe.py"
    if not architecture_file.exists():
        return

    original = architecture_file.read_text(encoding="utf-8")
    legacy_block = (
        "            else:\n"
        "                bbox, bbox_num = self.yolo_head.post_process(\n"
        "                    yolo_head_outs, self.inputs['scale_factor'])\n"
    )
    patched_block = (
        "            else:\n"
        "                post_out = self.yolo_head.post_process(\n"
        "                    yolo_head_outs, self.inputs['scale_factor'])\n"
        "                bbox, bbox_num = post_out[:2]\n"
    )
    if patched_block in original:
        return
    if legacy_block not in original:
        return

    architecture_file.write_text(original.replace(legacy_block, patched_block, 1), encoding="utf-8")
    if on_step is not None:
        on_step("已为 PP-YOLOE runtime 应用 Paddle 新版本兼容补丁。")


def _patch_yolor_runtime_compatibility(
    target: Path,
    *,
    on_step: Callable[[str], None] | None = None,
) -> None:
    patched_any = False
    for relative in ("utils/datasets.py", "utils/general.py"):
        target_file = target / relative
        if not target_file.exists():
            continue
        original = target_file.read_text(encoding="utf-8")
        patched = original.replace(".astype(np.int)", ".astype(int)")
        if patched == original:
            continue
        target_file.write_text(patched, encoding="utf-8")
        patched_any = True
    loss_file = target / "utils" / "loss.py"
    if loss_file.exists():
        original = loss_file.read_text(encoding="utf-8")
        legacy_pattern = re.compile(
            r"^(?P<indent>\s*)indices\.append\(\(b, a, gj\.clamp_\(0, gain\[3\] - 1\), gi\.clamp_\(0, gain\[2\] - 1\)\)\)(?P<comment>\s*#.*)?$",
            re.MULTILINE,
        )
        if "max_gj = int(gain[3].item() - 1)" not in original and legacy_pattern.search(original):

            def _replace_legacy_indices(match: re.Match[str]) -> str:
                indent = match.group("indent")
                comment = match.group("comment") or ""
                return (
                    f"{indent}max_gj = int(gain[3].item() - 1)\n"
                    f"{indent}max_gi = int(gain[2].item() - 1)\n"
                    f"{indent}indices.append((b, a, gj.clamp_(0, max_gj), gi.clamp_(0, max_gi))){comment}"
                )

            loss_file.write_text(legacy_pattern.sub(_replace_legacy_indices, original, count=1), encoding="utf-8")
            patched_any = True
    if patched_any and on_step is not None:
        on_step("已为 YOLOR runtime 应用 NumPy 新版本兼容补丁。")


def _patch_yolo_nas_runtime_compatibility(
    target: Path,
    *,
    on_step: Callable[[str], None] | None = None,
) -> None:
    registry_file = target / "src" / "super_gradients" / "common" / "registry" / "albumentation.py"
    patched_any = False
    if registry_file.exists():
        original = registry_file.read_text(encoding="utf-8")
        if "_safe_issubclass" not in original and "imported_albumentations_failure = None" in original:
            helper_block = (
                "\n\n"
                "def _safe_issubclass(candidate, base_class) -> bool:\n"
                "    try:\n"
                "        return inspect.isclass(candidate) and issubclass(candidate, base_class)\n"
                "    except TypeError:\n"
                "        return False\n"
            )
            patched = original.replace(
                "imported_albumentations_failure = None", "imported_albumentations_failure = None" + helper_block, 1
            )
            patched = patched.replace("if issubclass(cls, BasicTransform)", "if _safe_issubclass(cls, BasicTransform)")
            patched = patched.replace("if issubclass(cls, BaseCompose)", "if _safe_issubclass(cls, BaseCompose)")
            registry_file.write_text(patched, encoding="utf-8")
            patched_any = True

    checkpoint_file = target / "src" / "super_gradients" / "training" / "utils" / "checkpoint_utils.py"
    if checkpoint_file.exists():
        checkpoint_text = checkpoint_file.read_text(encoding="utf-8")
        legacy_pattern = re.compile(
            r'^(?P<indent>\s*)unique_filename = url\.split\("https://sghub\.deci\.ai/models/"\)\[1\]\.replace\("/", "_"\)\.replace\(" ", "_"\)$',
            re.MULTILINE,
        )
        if 'if "https://sghub.deci.ai/models/" in url:' not in checkpoint_text and legacy_pattern.search(
            checkpoint_text
        ):

            def _replace_legacy_filename(match: re.Match[str]) -> str:
                indent = match.group("indent")
                return (
                    f'{indent}if "https://sghub.deci.ai/models/" in url:\n'
                    f'{indent}    unique_filename = url.split("https://sghub.deci.ai/models/")[1].replace("/", "_").replace(" ", "_")\n'
                    f"{indent}else:\n"
                    f'{indent}    unique_filename = url.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1].replace(" ", "_") or "pretrained_weights.pth"'
                )

            checkpoint_file.write_text(
                legacy_pattern.sub(_replace_legacy_filename, checkpoint_text, count=1), encoding="utf-8"
            )
            patched_any = True

    if patched_any and on_step is not None:
        on_step("已为 YOLO-NAS runtime 应用 albumentations 与权重 URL 兼容补丁。")


__all__ = [
    "_patch_darknet_no_gpu_project_for_headless_build",
    "_patch_ppyoloe_runtime_compatibility",
    "_patch_yolor_runtime_compatibility",
    "_patch_yolo_nas_runtime_compatibility",
]
