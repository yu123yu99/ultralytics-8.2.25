#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Command builders and capability probes for legacy YOLO runtimes."""
from __future__ import annotations

from pathlib import Path
import re
import sys

from yolov8.utils.yolo_legacy_runtime_common import _infer_legacy_task_type, _normalize_legacy_task
from yolov8.utils.yolo_legacy_runtime_constants import (
    _LEGACY_TASK_LABELS,
    _SCRIPT_CANDIDATES,
    _TASK_SCRIPT_OVERRIDES,
    _YOLOV6_CLASSIFY_MARKERS,
    _YOLOV6_SEGMENT_MARKERS,
    _YOLOV7_CLASSIFY_MARKERS,
    _YOLOV7_SEGMENT_MARKERS,
    _YOLOV7_U7_SEGMENT_MARKERS,
)
from yolov8.utils.yolo_legacy_runtime_results import LegacyRuntimeInfo


def _resolve_legacy_task_scripts(
    runtime: LegacyRuntimeInfo,
    task_type: str | None,
) -> tuple[str, str]:
    normalized_task = _normalize_legacy_task(task_type)
    if normalized_task == "detect":
        return runtime.train_script, runtime.val_script

    if normalized_task == "segment":
        if runtime.family == "yolov6" and _legacy_runtime_has_yolov6_segment_support(runtime):
            train_script = _resolve_first_relative_path(
                runtime, "tools/train.py", "seg/tools/train.py", "segment/train.py"
            )
            val_script = _resolve_first_relative_path(runtime, "tools/eval.py", "seg/tools/eval.py", "segment/val.py")
            return train_script or "", val_script or ""
        if runtime.family == "yolov7" and _legacy_runtime_has_yolov7_u7_segment_support(runtime):
            train_script = _resolve_first_relative_path(runtime, "seg/segment/train.py", "u7/seg/segment/train.py")
            val_script = _resolve_first_relative_path(runtime, "seg/segment/val.py", "u7/seg/segment/val.py")
            return train_script or "", val_script or ""
        if runtime.family == "yolov7" and _legacy_runtime_has_yolov7_mask_support(runtime):
            train_script = _resolve_first_relative_path(runtime, "mask/train.py", "train.py")
            val_script = _resolve_first_relative_path(runtime, "mask/val.py", "test.py")
            return train_script or "", val_script or ""
    if (
        normalized_task == "classify"
        and runtime.family == "yolov6"
        and _legacy_runtime_has_yolov6_classify_support(runtime)
    ):
        train_script = _resolve_first_relative_path(
            runtime, "cls/train.py", "classify/train.py", "classification/train.py"
        )
        val_script = _resolve_first_relative_path(runtime, "cls/val.py", "classify/val.py", "classification/val.py")
        return train_script or "", val_script or ""
    if (
        normalized_task == "classify"
        and runtime.family == "yolov7"
        and _legacy_runtime_has_yolov7_classify_support(runtime)
    ):
        train_script = _resolve_first_relative_path(
            runtime, "cls/train.py", "u7/cls/train.py", "classification/train.py"
        )
        val_script = _resolve_first_relative_path(runtime, "cls/val.py", "u7/cls/val.py", "classification/val.py")
        return train_script or "", val_script or ""

    overrides = _TASK_SCRIPT_OVERRIDES.get(runtime.family, {}).get(normalized_task, {})
    train_script = ""
    val_script = ""
    for relative in overrides.get("train", ()):
        candidate = Path(runtime.root_dir) / relative
        if candidate.exists():
            train_script = str(candidate)
            break
    for relative in overrides.get("val", ()):
        candidate = Path(runtime.root_dir) / relative
        if candidate.exists():
            val_script = str(candidate)
            break
    return train_script, val_script


def _legacy_runtime_has_any_marker(runtime: LegacyRuntimeInfo, markers: tuple[str, ...]) -> bool:
    for relative in markers:
        if _resolve_relative_path(runtime, relative):
            return True
    return False


def _legacy_runtime_has_yolov6_segment_support(runtime: LegacyRuntimeInfo) -> bool:
    return runtime.family == "yolov6" and _legacy_runtime_has_any_marker(runtime, _YOLOV6_SEGMENT_MARKERS)


def _legacy_runtime_has_yolov6_classify_support(runtime: LegacyRuntimeInfo) -> bool:
    return runtime.family == "yolov6" and _legacy_runtime_has_any_marker(runtime, _YOLOV6_CLASSIFY_MARKERS)


def _legacy_runtime_has_yolov7_segment_support(runtime: LegacyRuntimeInfo) -> bool:
    return runtime.family == "yolov7" and (
        _legacy_runtime_has_any_marker(runtime, _YOLOV7_SEGMENT_MARKERS)
        or _legacy_runtime_has_any_marker(runtime, _YOLOV7_U7_SEGMENT_MARKERS)
    )


def _legacy_runtime_has_yolov7_mask_support(runtime: LegacyRuntimeInfo) -> bool:
    return runtime.family == "yolov7" and _legacy_runtime_has_any_marker(runtime, _YOLOV7_SEGMENT_MARKERS)


def _legacy_runtime_has_yolov7_u7_segment_support(runtime: LegacyRuntimeInfo) -> bool:
    return runtime.family == "yolov7" and _legacy_runtime_has_any_marker(runtime, _YOLOV7_U7_SEGMENT_MARKERS)


def _legacy_runtime_has_yolov7_classify_support(runtime: LegacyRuntimeInfo) -> bool:
    return runtime.family == "yolov7" and _legacy_runtime_has_any_marker(runtime, _YOLOV7_CLASSIFY_MARKERS)



def _normalize_device(device: str) -> str:
    device = str(device or "cpu").strip().lower()
    if device == "auto":
        try:
            import torch

            return "0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    if device.startswith("cuda:"):
        return device.split(":", 1)[1]
    return device


def _legacy_project_dir(kind: str, task_type: str = "detect") -> str:
    normalized_task = _normalize_legacy_task(task_type)
    suffix_map = {
        "detect": "",
        "classify": "-cls",
        "segment": "-seg",
    }
    suffix = suffix_map.get(normalized_task, "")
    return str(Path("runs") / (("train" if kind == "train" else "val") + suffix))


def _legacy_run_name(weights: str | Path, suffix: str) -> str:
    stem = Path(str(weights)).stem
    return f"{stem}_{suffix}"


def _resolve_relative_path(runtime: LegacyRuntimeInfo, relative: str) -> str:
    candidate = Path(runtime.root_dir) / relative
    return str(candidate) if candidate.exists() else ""


def _resolve_first_relative_path(runtime: LegacyRuntimeInfo, *relatives: str) -> str:
    for relative in relatives:
        candidate = _resolve_relative_path(runtime, relative)
        if candidate:
            return candidate
    return ""


def _resolve_weights_path(runtime: LegacyRuntimeInfo, weights: str) -> Path:
    raw = Path(str(weights or "").strip())
    if not str(raw):
        return raw
    if raw.is_absolute():
        return raw
    runtime_candidate = Path(runtime.root_dir) / raw
    if runtime_candidate.exists():
        return runtime_candidate.resolve()
    return (Path.cwd() / raw).resolve()


def _guess_legacy_variant(family: str, weights: str) -> str:
    stem = Path(str(weights or "")).stem.lower()
    if family == "yolov6":
        for variant in (
            "yolov6n6",
            "yolov6s6",
            "yolov6m6",
            "yolov6l6",
            "yolov6_tiny",
            "yolov6n",
            "yolov6s",
            "yolov6m",
            "yolov6l",
            "yolov6t",
        ):
            if variant in stem:
                return variant
        return "yolov6n"
    if family == "yolov7":
        for variant in ("yolov7-tiny", "yolov7-e6e", "yolov7-e6", "yolov7-d6", "yolov7-w6", "yolov7x", "yolov7"):
            if variant in stem:
                return variant
        return "yolov7"
    if family == "yolov9":
        for variant in (
            "yolov9-t",
            "yolov9-s",
            "yolov9-m",
            "yolov9-c",
            "yolov9-e",
            "gelan-t",
            "gelan-s",
            "gelan-m",
            "gelan-c",
            "gelan-e",
        ):
            if variant in stem:
                return variant
        return "gelan-s"
    return ""


def _normalize_legacy_variant_name(variant: str) -> str:
    normalized = str(variant or "").strip().lower().replace("-", "_")
    for suffix in ("_seg", "_cls"):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
    return normalized


def _resolve_legacy_train_cfg(
    runtime: LegacyRuntimeInfo,
    weights: str,
    explicit_cfg: str = "",
    task_type: str | None = None,
) -> str:
    if explicit_cfg:
        candidate = Path(explicit_cfg)
        if candidate.exists():
            return str(candidate.resolve())
        runtime_candidate = Path(runtime.root_dir) / explicit_cfg
        if runtime_candidate.exists():
            return str(runtime_candidate.resolve())
        return str(candidate)

    family = runtime.family
    normalized_task = _normalize_legacy_task(task_type)
    raw_variant = _guess_legacy_variant(family, weights)
    variant = _normalize_legacy_variant_name(raw_variant) if family in {"yolov6", "yolov7"} else raw_variant
    candidates: list[str] = []
    if family == "yolov6":
        if normalized_task == "segment" and _legacy_runtime_has_yolov6_segment_support(runtime):
            candidates.extend(
                [
                    f"configs/{variant}_seg_finetune.py",
                    f"configs/{variant}_seg.py",
                    "configs/yolov6s_seg_finetune.py",
                    "configs/yolov6s_seg.py",
                    "configs/yolov6n_seg_finetune.py",
                    "configs/yolov6n_seg.py",
                ]
            )
        else:
            if variant.startswith("yolov6t") or variant == "yolov6_tiny":
                candidates.extend(
                    [
                        f"configs/experiment/{variant}_finetune.py",
                        f"configs/experiment/{variant}.py",
                    ]
                )
            else:
                candidates.extend(
                    [
                        f"configs/{variant}_finetune.py",
                        f"configs/{variant}.py",
                    ]
                )
            candidates.extend(["configs/yolov6n_finetune.py", "configs/yolov6n.py"])
    elif family == "yolov7":
        if normalized_task == "classify" and _legacy_runtime_has_yolov7_classify_support(runtime):
            candidates.extend(
                [
                    "cls/models/yolov7.yaml",
                    "cls/models/hub/yolov3.yaml",
                ]
            )
        elif normalized_task == "segment" and _legacy_runtime_has_yolov7_u7_segment_support(runtime):
            candidates.extend(
                [
                    "seg/models/segment/yolov7-seg.yaml",
                    "seg/models/yolov7-seg.yaml",
                ]
            )
        elif normalized_task == "segment" and _legacy_runtime_has_yolov7_mask_support(runtime):
            candidates.extend(
                [
                    "cfg/yolov7-mask.yaml",
                    "cfg/training/yolov7.yaml",
                ]
            )
        else:
            if variant == "yolov7x":
                candidates.append("cfg/training/yolov7x.yaml")
            else:
                candidates.append(f"cfg/training/{variant}.yaml")
            candidates.append("cfg/training/yolov7.yaml")
    elif family == "yolov9":
        candidates.append(f"models/detect/{variant}.yaml")
        candidates.extend(["models/detect/gelan-s.yaml", "models/detect/yolov9-s.yaml"])

    for relative in candidates:
        resolved = _resolve_relative_path(runtime, relative)
        if resolved:
            return resolved
    return ""


def _resolve_legacy_hyp(
    runtime: LegacyRuntimeInfo,
    explicit_hyp: str = "",
    task_type: str | None = None,
) -> str:
    if explicit_hyp:
        candidate = Path(explicit_hyp)
        if candidate.exists():
            return str(candidate.resolve())
        runtime_candidate = Path(runtime.root_dir) / explicit_hyp
        if runtime_candidate.exists():
            return str(runtime_candidate.resolve())
        return str(candidate)

    normalized_task = _normalize_legacy_task(task_type)
    if runtime.family == "yolov7" and normalized_task == "classify":
        return _resolve_relative_path(runtime, "cls/data/hyps/hyp.scratch-low.yaml")
    if runtime.family == "yolov7" and normalized_task == "segment":
        if _legacy_runtime_has_yolov7_u7_segment_support(runtime):
            return _resolve_relative_path(runtime, "seg/data/hyps/hyp.scratch-low.yaml")
        return _resolve_relative_path(runtime, "data/hyp.scratch.mask.yaml")
    if runtime.family == "yolov7":
        return _resolve_relative_path(runtime, "data/hyp.scratch.p5.yaml")
    if runtime.family == "yolov9":
        return _resolve_relative_path(runtime, "data/hyps/hyp.scratch-high.yaml")
    return ""


def _prepare_yolov6_train_config(
    runtime: LegacyRuntimeInfo,
    *,
    weights: str,
    cfg: str = "",
    task_type: str | None = "detect",
) -> str:
    resolved_cfg = _resolve_legacy_train_cfg(runtime, weights, explicit_cfg=cfg, task_type=task_type)
    if not resolved_cfg:
        raise RuntimeError("未找到 YOLOv6 训练配置文件，请检查 runtime 完整性。")

    if not str(weights or "").strip():
        return resolved_cfg

    weights_path = _resolve_weights_path(runtime, weights)
    if not weights_path.exists():
        return resolved_cfg

    text = Path(resolved_cfg).read_text(encoding="utf-8")
    replaced, count = re.subn(
        r"pretrained\s*=\s*['\"][^'\"]*['\"]",
        f"pretrained=r'{weights_path.as_posix()}'",
        text,
        count=1,
    )
    if count == 0:
        return resolved_cfg

    bridge_dir = Path(runtime.root_dir) / ".codex_legacy_bridge"
    bridge_dir.mkdir(parents=True, exist_ok=True)
    bridge_cfg = bridge_dir / f"{Path(resolved_cfg).stem}_{weights_path.stem}.py"
    bridge_cfg.write_text(replaced, encoding="utf-8")
    return str(bridge_cfg)


def build_legacy_train_command(
    runtime: LegacyRuntimeInfo,
    *,
    weights: str,
    data: str,
    imgsz: int,
    epochs: int,
    batch: int,
    device: str,
    resume: bool = False,
    run_name: str = "",
    project_dir: str = "",
    cfg: str = "",
    hyp: str = "",
    workers: int | None = None,
) -> tuple[list[str], str]:
    task_type = _infer_legacy_task_type(weights)
    train_script, _val_script = _resolve_legacy_task_scripts(runtime, task_type)
    if not train_script:
        raise RuntimeError(runtime.describe())

    project = project_dir or _legacy_project_dir("train", task_type=task_type)
    name = run_name or _legacy_run_name(weights, "legacy_train")
    worker_count = max(0, int(workers if workers is not None else 0))
    command = [sys.executable, train_script]
    if task_type == "classify" and runtime.family not in {"yolov7"}:
        command.extend(
            [
                "--model",
                str(weights),
                "--data",
                str(data),
                "--epochs",
                str(int(epochs)),
                "--batch-size",
                str(int(batch)),
                "--imgsz",
                str(int(imgsz)),
                "--device",
                _normalize_device(device),
                "--project",
                str(project),
                "--name",
                name,
                "--exist-ok",
                "--workers",
                str(worker_count),
            ]
        )
        return command, str(Path(project) / name)

    if runtime.family == "yolov6":
        if task_type == "segment":
            if not _legacy_runtime_has_yolov6_segment_support(runtime):
                raise RuntimeError("未检测到 yolov6-seg 分支布局，当前无法启动 YOLOv6 实例分割训练。")
            resolved_cfg = _prepare_yolov6_train_config(
                runtime,
                weights=weights,
                cfg=cfg,
                task_type=task_type,
            )
        else:
            resolved_cfg = _prepare_yolov6_train_config(runtime, weights=weights, cfg=cfg, task_type=task_type)
        command.extend(
            [
                "--data-path",
                str(data),
                "--conf-file",
                resolved_cfg,
                "--img-size",
                str(int(imgsz)),
                "--batch-size",
                str(int(batch)),
                "--epochs",
                str(int(epochs)),
                "--device",
                _normalize_device(device),
                "--output-dir",
                str(project),
                "--name",
                name,
                "--workers",
                str(worker_count),
                "--eval-final-only",
            ]
        )
        if resume:
            command.extend(["--resume", str(weights)])
    elif runtime.family == "yolov7":
        resolved_cfg = _resolve_legacy_train_cfg(runtime, weights, explicit_cfg=cfg, task_type=task_type)
        resolved_hyp = _resolve_legacy_hyp(runtime, explicit_hyp=hyp, task_type=task_type)
        if task_type == "classify" and _legacy_runtime_has_yolov7_classify_support(runtime):
            command.extend(
                [
                    "--weights",
                    str(weights),
                    "--data",
                    str(data),
                    "--epochs",
                    str(int(epochs)),
                    "--device",
                    _normalize_device(device),
                    "--project",
                    str(project),
                    "--name",
                    name,
                    "--exist-ok",
                    "--imgsz",
                    str(int(imgsz)),
                    "--batch-size",
                    str(int(batch)),
                    "--workers",
                    str(worker_count),
                ]
            )
        elif task_type == "segment" and _legacy_runtime_has_yolov7_u7_segment_support(runtime):
            command.extend(
                [
                    "--weights",
                    str(weights),
                    "--data",
                    str(data),
                    "--epochs",
                    str(int(epochs)),
                    "--device",
                    _normalize_device(device),
                    "--project",
                    str(project),
                    "--name",
                    name,
                    "--exist-ok",
                    "--imgsz",
                    str(int(imgsz)),
                    "--batch-size",
                    str(int(batch)),
                    "--workers",
                    str(worker_count),
                ]
            )
        else:
            command.extend(
                [
                    "--weights",
                    str(weights),
                    "--data",
                    str(data),
                    "--epochs",
                    str(int(epochs)),
                    "--device",
                    _normalize_device(device),
                    "--project",
                    str(project),
                    "--name",
                    name,
                    "--exist-ok",
                    "--img-size",
                    str(int(imgsz)),
                    str(int(imgsz)),
                    "--batch-size",
                    str(int(batch)),
                    "--workers",
                    str(worker_count),
                ]
            )
        if resolved_cfg:
            command.extend(["--cfg", resolved_cfg])
        if resolved_hyp:
            command.extend(["--hyp", resolved_hyp])
        if resume:
            command.append("--resume")
    else:
        resolved_cfg = _resolve_legacy_train_cfg(runtime, weights, explicit_cfg=cfg, task_type=task_type)
        resolved_hyp = _resolve_legacy_hyp(runtime, explicit_hyp=hyp, task_type=task_type)
        command.extend(
            [
                "--weights",
                str(weights),
                "--data",
                str(data),
                "--epochs",
                str(int(epochs)),
                "--device",
                _normalize_device(device),
                "--project",
                str(project),
                "--name",
                name,
                "--exist-ok",
                "--imgsz",
                str(int(imgsz)),
                "--batch-size",
                str(int(batch)),
                "--workers",
                str(worker_count),
            ]
        )
        if resolved_cfg:
            command.extend(["--cfg", resolved_cfg])
        if resolved_hyp:
            command.extend(["--hyp", resolved_hyp])
        if resume:
            command.append("--resume")
    return command, str(Path(project) / name)


def build_legacy_val_command(
    runtime: LegacyRuntimeInfo,
    *,
    weights: str,
    data: str,
    imgsz: int,
    batch: int,
    device: str,
    run_name: str = "",
    project_dir: str = "",
    cfg: str = "",
    workers: int | None = None,
) -> tuple[list[str], str]:
    task_type = _infer_legacy_task_type(weights)
    _train_script, val_script = _resolve_legacy_task_scripts(runtime, task_type)
    if not val_script:
        raise RuntimeError(runtime.describe())

    project = project_dir or _legacy_project_dir("val", task_type=task_type)
    name = run_name or _legacy_run_name(weights, "legacy_val")
    worker_count = max(0, int(workers if workers is not None else 0))
    command = [sys.executable, val_script, "--weights", str(weights), "--device", _normalize_device(device)]
    if task_type == "classify":
        command.extend(
            [
                "--data",
                str(data),
                "--imgsz",
                str(int(imgsz)),
                "--batch-size",
                str(int(batch)),
                "--project",
                str(project),
                "--name",
                name,
                "--exist-ok",
                "--workers",
                str(worker_count),
            ]
        )
        return command, str(Path(project) / name)
    if runtime.family == "yolov7" and task_type == "segment" and _legacy_runtime_has_yolov7_u7_segment_support(runtime):
        command.extend(
            [
                "--data",
                str(data),
                "--imgsz",
                str(int(imgsz)),
                "--batch-size",
                str(int(batch)),
                "--workers",
                str(worker_count),
                "--project",
                str(project),
                "--name",
                name,
                "--exist-ok",
            ]
        )
        return command, str(Path(project) / name)

    if runtime.family == "yolov6":
        resolved_cfg = _resolve_legacy_train_cfg(runtime, weights, explicit_cfg=cfg, task_type=task_type)
        command.extend(
            [
                "--data",
                str(data),
                "--img-size",
                str(int(imgsz)),
                "--batch-size",
                str(int(batch)),
                "--task",
                "val",
                "--save_dir",
                str(project),
                "--name",
                name,
            ]
        )
        if resolved_cfg:
            command.extend(["--config-file", resolved_cfg])
    elif runtime.family == "yolov7":
        command.extend(
            [
                "--data",
                str(data),
                "--img-size",
                str(int(imgsz)),
                "--batch-size",
                str(int(batch)),
                "--task",
                "val",
                "--project",
                str(project),
                "--name",
                name,
                "--exist-ok",
            ]
        )
    else:
        command.extend(
            [
                "--data",
                str(data),
                "--imgsz",
                str(int(imgsz)),
                "--batch-size",
                str(int(batch)),
                "--task",
                "val",
                "--project",
                str(project),
                "--name",
                name,
                "--exist-ok",
                "--workers",
                str(worker_count),
            ]
        )
    return command, str(Path(project) / name)



__all__ = [
    "_legacy_project_dir",
    "_legacy_run_name",
    "_legacy_runtime_has_any_marker",
    "_legacy_runtime_has_yolov6_classify_support",
    "_legacy_runtime_has_yolov6_segment_support",
    "_legacy_runtime_has_yolov7_classify_support",
    "_legacy_runtime_has_yolov7_mask_support",
    "_legacy_runtime_has_yolov7_segment_support",
    "_legacy_runtime_has_yolov7_u7_segment_support",
    "_normalize_device",
    "_normalize_legacy_variant_name",
    "_prepare_yolov6_train_config",
    "_resolve_first_relative_path",
    "_resolve_legacy_hyp",
    "_resolve_legacy_task_scripts",
    "_resolve_legacy_train_cfg",
    "_resolve_relative_path",
    "_resolve_weights_path",
    "build_legacy_train_command",
    "build_legacy_val_command",
]
