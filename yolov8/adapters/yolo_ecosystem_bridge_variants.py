#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model variant and config resolution helpers for YOLO ecosystem bridges."""
from __future__ import annotations

from pathlib import Path
import json

from yolov8.adapters.yolo_ecosystem_bridge_runtime_helpers import (
    _probe_python_path,
    _resolve_runtime_relative,
)
from yolov8.utils.yolo_ecosystem_runtime import EcosystemRuntimeInfo

_YOLOX_VARIANT_SPECS = {
    "yolox_nano": {"depth": 0.33, "width": 0.25},
    "yolox_tiny": {"depth": 0.33, "width": 0.375},
    "yolox_s": {"depth": 0.33, "width": 0.50},
    "yolox_m": {"depth": 0.67, "width": 0.75},
    "yolox_l": {"depth": 1.00, "width": 1.00},
    "yolox_x": {"depth": 1.33, "width": 1.25},
}
_YOLONAS_VARIANTS = ("yolo_nas_s", "yolo_nas_m", "yolo_nas_l")
_PPYOLOE_DEFAULT_CONFIGS = (
    "configs/ppyoloe/ppyoloe_plus_crn_t_auxhead_320_300e_coco.yml",
    "configs/ppyoloe/ppyoloe_plus_crn_s_80e_coco.yml",
    "configs/ppyoloe/ppyoloe_crn_s_300e_coco.yml",
)


def _guess_yolor_variant(weights: str) -> str:
    stem = Path(str(weights or "")).stem.lower()
    for variant in (
        "yolor_csp_x",
        "yolor_csp_star",
        "yolor_csp",
        "yolor_p6",
        "yolor_w6",
        "yolor_e6",
        "yolor_d6",
    ):
        if variant in stem:
            return variant
    return "yolor_csp"


def _resolve_yolor_cfg(runtime: EcosystemRuntimeInfo, weights: str, explicit_cfg: str = "") -> str:
    if explicit_cfg:
        candidate = Path(explicit_cfg)
        if candidate.exists():
            return str(candidate.resolve())
        return _resolve_runtime_relative(runtime, explicit_cfg) or str(candidate)

    variant = _guess_yolor_variant(weights)
    candidates = [
        f"cfg/{variant}.cfg",
        f"cfg/{variant}.yaml",
        "cfg/yolor_csp.cfg",
    ]
    for relative in candidates:
        resolved = _resolve_runtime_relative(runtime, relative)
        if resolved:
            return resolved
    return ""


def _resolve_yolor_hyp(runtime: EcosystemRuntimeInfo, imgsz: int, explicit_hyp: str = "") -> str:
    if explicit_hyp:
        candidate = Path(explicit_hyp)
        if candidate.exists():
            return str(candidate.resolve())
        return _resolve_runtime_relative(runtime, explicit_hyp) or str(candidate)

    candidates = (
        ["data/hyp.scratch.1280.yaml", "hyp.scratch.1280.yaml"]
        if imgsz >= 1024
        else ["data/hyp.scratch.640.yaml", "hyp.scratch.640.yaml"]
    )
    for relative in candidates:
        resolved = _resolve_runtime_relative(runtime, relative)
        if resolved:
            return resolved
    return ""


def _darknet_entry_command(entry: str) -> list[str]:
    return [str(entry)]


def _darknet_entry_supports_gpu(entry: str) -> bool:
    name = Path(str(entry or "")).name.lower()
    return bool(name) and "no_gpu" not in name


def _guess_darknet_cfg_candidates(family: str, weights: str) -> list[str]:
    stem = Path(str(weights or "")).stem.lower()
    candidates: list[str] = []
    if stem:
        candidates.append(f"cfg/{stem}.cfg")
    if family == "yolov4":
        if "tiny" in stem:
            candidates.append("cfg/yolov4-tiny.cfg")
        if "csp" in stem:
            candidates.append("cfg/yolov4-csp.cfg")
        candidates.append("cfg/yolov4.cfg")
    else:
        if "tiny" in stem:
            candidates.append("cfg/yolov3-tiny.cfg")
        if "spp" in stem:
            candidates.append("cfg/yolov3-spp.cfg")
        candidates.append("cfg/yolov3.cfg")
    return candidates


def _resolve_darknet_cfg(
    runtime: EcosystemRuntimeInfo,
    family: str,
    weights: str,
    explicit_cfg: str = "",
) -> str:
    if explicit_cfg:
        candidate = Path(explicit_cfg)
        if candidate.exists():
            return str(candidate.resolve())
        return _resolve_runtime_relative(runtime, explicit_cfg) or str(candidate)

    for relative in _guess_darknet_cfg_candidates(family, weights):
        resolved = _resolve_runtime_relative(runtime, relative)
        if resolved:
            return resolved
    return ""


def _resolve_yolox_variant(weights: str) -> str:
    raw = str(weights or "").strip()
    if not raw:
        return ""
    path = Path(raw)
    stem = path.stem.lower()
    for variant in _YOLOX_VARIANT_SPECS:
        if variant in stem:
            return variant
    if stem.startswith("yolox"):
        suffix = stem.split("yolox", 1)[1].lstrip("_-")
        if suffix:
            candidate = f"yolox_{suffix.split('.')[0]}"
            if candidate in _YOLOX_VARIANT_SPECS:
                return candidate
    metadata_file = path.with_name(path.name + ".bridge.json")
    if metadata_file.exists():
        try:
            payload = json.loads(metadata_file.read_text(encoding="utf-8"))
        except Exception:
            payload = {}
        candidate = str(payload.get("variant", "")).strip().lower().replace("-", "_")
        if candidate in _YOLOX_VARIANT_SPECS:
            return candidate
    return ""


def _resolve_yolo_nas_variant(weights: str) -> str:
    raw = str(weights or "").strip().lower().replace("-", "_")
    for variant in _YOLONAS_VARIANTS:
        if variant in raw:
            return variant
    stem = Path(raw).stem
    compact = stem.replace("_", "")
    if compact.startswith("yolonas"):
        suffix = compact.split("yolonas", 1)[1]
        if suffix:
            candidate = f"yolo_nas_{suffix[0]}"
            if candidate in _YOLONAS_VARIANTS:
                return candidate
    metadata_file = Path(str(weights or "")).with_name(Path(str(weights or "")).name + ".bridge.json")
    if metadata_file.exists():
        try:
            payload = json.loads(metadata_file.read_text(encoding="utf-8"))
        except Exception:
            payload = {}
        candidate = str(payload.get("variant", "")).strip().lower().replace("-", "_")
        if candidate in _YOLONAS_VARIANTS:
            return candidate
    return ""


def _resolve_yolo_nas_recipe_name(variant: str) -> str:
    return "coco2017_yolo_nas_s"


def _yolo_nas_uses_pretrained_coco(weights: str, variant: str) -> bool:
    stem = Path(str(weights or "")).stem.lower().replace("-", "_")
    return (
        bool(variant)
        and variant in stem
        and "coco" in stem
        and "ckpt" not in stem
        and not stem.endswith("_best")
        and not stem.endswith("_last")
    )


def _guess_ppyoloe_cfg_candidates(weights: str) -> list[str]:
    stem = Path(str(weights or "")).stem.lower()
    stem = stem.replace(".pdparams", "").replace(".pdopt", "")
    candidates: list[str] = []
    if stem:
        candidates.extend(
            [
                f"configs/ppyoloe/{stem}.yml",
                f"configs/ppyoloe/{stem}.yaml",
            ]
        )
        if stem.endswith("_best") or stem.endswith("_last"):
            base = stem.rsplit("_", 1)[0]
            candidates.extend(
                [
                    f"configs/ppyoloe/{base}.yml",
                    f"configs/ppyoloe/{base}.yaml",
                ]
            )
    candidates.extend(_PPYOLOE_DEFAULT_CONFIGS)
    ordered: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate not in seen:
            seen.add(candidate)
            ordered.append(candidate)
    return ordered


def _resolve_ppyoloe_cfg(runtime: EcosystemRuntimeInfo, weights: str, explicit_cfg: str = "") -> str:
    if explicit_cfg:
        candidate = Path(explicit_cfg)
        if candidate.exists():
            return str(candidate.resolve())
        return _resolve_runtime_relative(runtime, explicit_cfg) or str(candidate)

    for relative in _guess_ppyoloe_cfg_candidates(weights):
        resolved = _resolve_runtime_relative(runtime, relative)
        if resolved:
            return resolved
    return ""


def _resolve_ppyoloe_export_python(runtime: EcosystemRuntimeInfo) -> str:
    candidate = str(getattr(runtime, "export_python", "") or "").strip()
    if not candidate:
        return str(_probe_python_path())
    path = Path(candidate).expanduser()
    return str(path.resolve()) if path.exists() else candidate


__all__ = [
    "_PPYOLOE_DEFAULT_CONFIGS",
    "_YOLONAS_VARIANTS",
    "_YOLOX_VARIANT_SPECS",
    "_darknet_entry_command",
    "_darknet_entry_supports_gpu",
    "_guess_darknet_cfg_candidates",
    "_guess_ppyoloe_cfg_candidates",
    "_guess_yolor_variant",
    "_resolve_darknet_cfg",
    "_resolve_ppyoloe_cfg",
    "_resolve_ppyoloe_export_python",
    "_resolve_yolo_nas_recipe_name",
    "_resolve_yolo_nas_variant",
    "_resolve_yolor_cfg",
    "_resolve_yolor_hyp",
    "_resolve_yolox_variant",
    "_yolo_nas_uses_pretrained_coco",
]
