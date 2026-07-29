#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""YOLO 家族统一适配层。"""

# Adapter extensions resolve runtime bridge hooks from this host namespace.
# ruff: noqa: F401
from __future__ import annotations

from pathlib import Path
from typing import Any

from yolov8.utils.yolo_family_adapter_extensions import (
    install_yolo_family_adapter_extensions,
)

from yolov8.utils.yolo_legacy_runtime import (
    LEGACY_YOLO_FAMILIES,
    build_legacy_bridge_reason,
    build_legacy_export_reason,
    build_legacy_predict_reason,
    create_legacy_predict_adapter,
    discover_legacy_runtime,
    legacy_export_bridge_ready,
    legacy_predict_bridge_ready,
    legacy_task_bridge_ready,
)
from yolov8.utils.yolo_ecosystem_runtime import (
    EXTERNAL_YOLO_FAMILIES,
    discover_ecosystem_runtime,
)
from yolov8.utils.yolo_ecosystem_bridge import (
    build_ecosystem_bridge_reason,
    build_ecosystem_export_reason,
    build_ecosystem_predict_reason,
    create_ecosystem_predict_adapter,
    ecosystem_bridge_ready,
    ecosystem_export_bridge_ready,
    ecosystem_predict_bridge_ready,
    ecosystem_track_bridge_ready,
    preferred_ecosystem_export_format,
)

from yolov8.utils.yolo_family_adapter_common import (
    _CAPABILITY_LABELS,
    _CAPABILITY_ORDER,
    _DETECTION_LIKE_TASKS,
    _EXTERNAL_YOLO_FAMILY_PREFIXES,
    _LEGACY_YOLO_FAMILY_PREFIXES,
    _MODERN_YOLO_FAMILY_PREFIXES,
    _TASK_LABELS,
    YoloCapability,
    YoloModelProfile,
    _metric_float,
    _normalize_capability,
    _normalize_task,
    capability_to_label,
    family_to_version,
    infer_model_family,
    infer_model_task_type,
    infer_model_version,
    task_prefers_directory_dataset,
    task_type_to_label,
)

from yolov8.utils.yolo_family_adapter_metrics import (
    _branch_for_task,
    build_validation_metric_cards,
    default_validation_metric_cards,
    extract_validation_metrics,
    format_validation_summary,
    primary_metric_value_from_metrics,
    profile_from_metrics,
)


from yolov8.utils.yolo_family_adapter_support import (
    SUPPORT_MATRIX_MODEL_SPECS as _SUPPORT_MATRIX_MODEL_SPECS,
    support_matrix_model_specs,
)


def is_legacy_yolo_family(family: str | None) -> bool:
    return str(family or "").strip().lower() in LEGACY_YOLO_FAMILIES


def is_external_yolo_family(family: str | None) -> bool:
    return str(family or "").strip().lower() in EXTERNAL_YOLO_FAMILIES


def _build_disabled_capability(reason: str) -> YoloCapability:
    return YoloCapability(enabled=False, reason=reason)


def _capability_matrix_from_loaded_model(
    *,
    family: str,
    task_type: str,
    model: Any,
) -> dict[str, YoloCapability]:
    if is_legacy_yolo_family(family):
        runtime = discover_legacy_runtime(family)
        return _capability_matrix_from_family(
            family=family, task_type=task_type, runtime=runtime
        )

    base = _capability_matrix_from_family(family=family, task_type=task_type)
    task_label = task_type_to_label(task_type)
    callable_map = {
        "train": callable(getattr(model, "train", None)),
        "validate": callable(getattr(model, "val", None)),
        "predict": callable(getattr(model, "predict", None)),
        "track": callable(getattr(model, "track", None))
        and task_type in _DETECTION_LIKE_TASKS,
        "export": callable(getattr(model, "export", None)),
    }
    for capability, is_available in callable_map.items():
        current = base.get(capability, YoloCapability(enabled=False, reason=""))
        if not current.enabled:
            continue
        if not is_available:
            base[capability] = _build_disabled_capability(
                f"{family_to_version(family)} 的 {task_label} 当前未暴露统一{capability_to_label(capability)}方法。"
            )
    base["report"] = YoloCapability(
        enabled=base["validate"].enabled,
        reason="" if base["validate"].enabled else base["validate"].reason,
    )
    base["leaderboard"] = YoloCapability(
        enabled=base["validate"].enabled,
        reason="" if base["validate"].enabled else base["validate"].reason,
    )
    base["ab_test"] = YoloCapability(
        enabled=base["validate"].enabled and base["predict"].enabled,
        reason=""
        if base["validate"].enabled and base["predict"].enabled
        else base["validate"].reason or base["predict"].reason,
    )
    base["release"] = YoloCapability(
        enabled=base["predict"].enabled,
        reason="" if base["predict"].enabled else base["predict"].reason,
    )
    return base


def _capability_matrix_from_family(
    *,
    family: str,
    task_type: str,
    runtime=None,
) -> dict[str, YoloCapability]:
    task_type = _normalize_task(task_type)
    task_label = task_type_to_label(task_type)
    family_label = family_to_version(family)
    matrix: dict[str, YoloCapability] = {}

    if is_legacy_yolo_family(family):
        runtime = runtime or discover_legacy_runtime(family)
        runtime_missing_reason = runtime.describe()
        bridge_ready = legacy_task_bridge_ready(
            family,
            task_type=task_type,
            runtime=runtime,
        )
        bridge_reason = (
            ""
            if bridge_ready
            else build_legacy_bridge_reason(runtime, task_type=task_type)
        )
        detect_like = task_type in _DETECTION_LIKE_TASKS
        matrix["train"] = YoloCapability(
            runtime.can_train and bridge_ready,
            ""
            if runtime.can_train and bridge_ready
            else runtime_missing_reason
            if not runtime.can_train
            else bridge_reason,
        )
        matrix["validate"] = YoloCapability(
            runtime.can_val and bridge_ready,
            ""
            if runtime.can_val and bridge_ready
            else runtime_missing_reason
            if not runtime.can_val
            else bridge_reason,
        )
        matrix["predict"] = _build_disabled_capability(
            f"{runtime.display_name} legacy runtime 当前尚未接入统一推理桥接入口。"
        )
        matrix["track"] = _build_disabled_capability(
            f"{runtime.display_name} legacy runtime 当前尚未接入统一跟踪桥接入口。"
            if detect_like
            else f"{runtime.display_name} legacy runtime 的 {task_label} 当前不适用于统一跟踪入口。"
        )
        matrix["export"] = _build_disabled_capability(
            f"{runtime.display_name} legacy runtime 当前尚未接入统一导出桥接入口。"
        )
        matrix["report"] = YoloCapability(
            matrix["validate"].enabled,
            ""
            if matrix["validate"].enabled
            else matrix["validate"].reason or "当前无法生成验证报告。",
        )
        matrix["leaderboard"] = YoloCapability(
            matrix["validate"].enabled,
            ""
            if matrix["validate"].enabled
            else matrix["validate"].reason or "当前无法进入排行榜。",
        )
        matrix["ab_test"] = _build_disabled_capability(
            f"{runtime.display_name} legacy runtime 当前尚未接入统一推理入口，暂不纳入 A/B 实验链路。"
        )
        matrix["release"] = _build_disabled_capability(
            f"{runtime.display_name} legacy runtime 当前尚未接入统一推理入口，暂不开放发布链路。"
        )
        return matrix

    if is_external_yolo_family(family):
        runtime = runtime or discover_ecosystem_runtime(family)
        detect_only_reason = (
            f"{runtime.display_name} 当前登记为外部检测生态，"
            f"暂不支持 {task_label} 任务。"
        )
        bridge_reason = (
            f"已识别到 {runtime.display_name} runtime，"
            "当前版本先完成生态识别、设置与前置灰置；执行桥接将在后续阶段继续接入。"
        )
        runtime_missing_reason = runtime.describe()
        can_detect = task_type == "detect"
        unresolved_reason = (
            runtime_missing_reason
            if not runtime.available
            else (detect_only_reason if not can_detect else bridge_reason)
        )
        for capability in _CAPABILITY_ORDER:
            matrix[capability] = _build_disabled_capability(unresolved_reason)
        return matrix

    if family == "sam":
        disabled_reason = "SAM 更偏交互式分割模型，不属于标准 YOLO 训练/验证/发布链路。"
        matrix["train"] = _build_disabled_capability(disabled_reason)
        matrix["validate"] = _build_disabled_capability(disabled_reason)
        matrix["predict"] = YoloCapability(enabled=True, reason="")
        matrix["track"] = _build_disabled_capability("SAM 不适用于统一目标跟踪入口。")
        matrix["export"] = _build_disabled_capability("SAM 当前未接入统一导出入口。")
        matrix["report"] = _build_disabled_capability(disabled_reason)
        matrix["leaderboard"] = _build_disabled_capability(disabled_reason)
        matrix["ab_test"] = _build_disabled_capability(
            "SAM 当前不纳入模型 A/B 实验链路。"
        )
        matrix["release"] = YoloCapability(enabled=True, reason="")
        return matrix

    if family == "yolo_world":
        note = "YOLO-World 更适合开放词汇检测，建议配合类别文本与检测任务数据集使用。"
        matrix["train"] = YoloCapability(enabled=True, reason="")
        matrix["validate"] = YoloCapability(enabled=True, reason="")
        matrix["predict"] = YoloCapability(enabled=True, reason="")
        matrix["track"] = YoloCapability(
            enabled=task_type in _DETECTION_LIKE_TASKS,
            reason=""
            if task_type in _DETECTION_LIKE_TASKS
            else f"{task_label} 不适用于统一跟踪入口。",
        )
        matrix["export"] = _build_disabled_capability(
            "YOLO-World 当前未接入统一导出入口。"
        )
        matrix["report"] = YoloCapability(enabled=True, reason="")
        matrix["leaderboard"] = YoloCapability(enabled=True, reason="")
        matrix["ab_test"] = YoloCapability(
            enabled=task_type in _DETECTION_LIKE_TASKS,
            reason="" if task_type in _DETECTION_LIKE_TASKS else note,
        )
        matrix["release"] = YoloCapability(enabled=True, reason="")
        return matrix

    if family == "fastsam":
        matrix["train"] = _build_disabled_capability("FastSAM 当前不纳入统一训练入口。")
        matrix["validate"] = YoloCapability(enabled=True, reason="")
        matrix["predict"] = YoloCapability(enabled=True, reason="")
        matrix["track"] = _build_disabled_capability(
            "FastSAM 不适用于统一目标跟踪入口。"
        )
        matrix["export"] = YoloCapability(enabled=True, reason="")
        matrix["report"] = YoloCapability(enabled=True, reason="")
        matrix["leaderboard"] = YoloCapability(enabled=True, reason="")
        matrix["ab_test"] = _build_disabled_capability(
            "FastSAM 当前不纳入模型 A/B 实验链路。"
        )
        matrix["release"] = YoloCapability(enabled=True, reason="")
        return matrix

    export_enabled = family not in {"sam", "yolo_world"}
    track_enabled = task_type in _DETECTION_LIKE_TASKS
    matrix["train"] = YoloCapability(enabled=True, reason="")
    matrix["validate"] = YoloCapability(enabled=True, reason="")
    matrix["predict"] = YoloCapability(enabled=True, reason="")
    matrix["track"] = YoloCapability(
        enabled=track_enabled,
        reason=""
        if track_enabled
        else f"{family_label} 的 {task_label} 不适用于统一目标跟踪入口。",
    )
    matrix["export"] = YoloCapability(
        enabled=export_enabled,
        reason="" if export_enabled else f"{family_label} 当前未接入统一导出入口。",
    )
    matrix["report"] = YoloCapability(enabled=True, reason="")
    matrix["leaderboard"] = YoloCapability(enabled=True, reason="")
    matrix["ab_test"] = YoloCapability(enabled=True, reason="")
    matrix["release"] = YoloCapability(enabled=True, reason="")
    return matrix


def capability_matrix_to_flags(
    capabilities: dict[str, YoloCapability],
) -> dict[str, bool]:
    return {
        "supports_train": bool(
            capabilities.get("train", YoloCapability(False)).enabled
        ),
        "supports_val": bool(
            capabilities.get("validate", YoloCapability(False)).enabled
        ),
        "supports_predict": bool(
            capabilities.get("predict", YoloCapability(False)).enabled
        ),
        "supports_export": bool(
            capabilities.get("export", YoloCapability(False)).enabled
        ),
        "supports_track": bool(
            capabilities.get("track", YoloCapability(False)).enabled
        ),
    }


def build_model_profile(model_path: str | Path, config=None) -> YoloModelProfile:
    family = infer_model_family(model_path)
    task_type = infer_model_task_type(model_path)
    notes: list[str] = []
    runtime = None
    loader_name = "YOLO"
    source_module = ""

    if is_legacy_yolo_family(family):
        runtime = discover_legacy_runtime(family, config=config)
        loader_name = "LegacyRuntimeBridge"
        source_module = runtime.root_dir
        if runtime.available:
            notes.append(
                f"已发现 {runtime.display_name} runtime，可通过 legacy 桥接完成训练/验证。"
            )
            notes.extend(runtime.discovery_notes)
        else:
            notes.append(runtime.missing_reason)
        if task_type != "detect":
            notes.append("当前 legacy runtime 仅接入旧版目标检测训练/验证链路。")
    elif is_external_yolo_family(family):
        runtime = discover_ecosystem_runtime(family, config=config)
        loader_name = "EcosystemRuntimeRegistry"
        source_module = runtime.root_dir
        if runtime.available:
            notes.append(
                f"已识别到 {runtime.display_name} 外部生态 runtime，可纳入统一能力矩阵治理。"
            )
            notes.extend(runtime.discovery_notes)
        else:
            notes.append(runtime.missing_reason)
        if task_type != "detect":
            notes.append("当前外部生态家族默认按检测主链治理，其他任务会先灰置。")
    elif family == "sam":
        notes.append("SAM 更偏交互式分割模型，不属于标准 YOLO 训练/验证/发布链路。")
    elif family == "yolo_world":
        notes.append(
            "YOLO-World 更适合开放词汇检测，建议配合类别文本与检测任务数据集使用。"
        )

    capabilities = _capability_matrix_from_family(
        family=family, task_type=task_type, runtime=runtime
    )
    capabilities = _apply_external_ecosystem_bridge_capabilities_v2(
        family=family,
        task_type=task_type,
        runtime=runtime,
        capabilities=capabilities,
        model_path=model_path,
    )
    flags = capability_matrix_to_flags(capabilities)
    return YoloModelProfile(
        family=family,
        version=infer_model_version(model_path),
        task_type=task_type,
        task_label=task_type_to_label(task_type),
        display_name=Path(str(model_path or "")).name,
        loader_name=loader_name,
        source_module=source_module,
        notes=notes,
        capabilities=capabilities,
        **flags,
    )


def build_yolo_support_matrix(config=None) -> list[YoloModelProfile]:
    return [
        build_model_profile(model_name, config=config)
        for _, _, model_name in support_matrix_model_specs()
    ]


def _load_ultralytics_registry() -> tuple[Any, dict[str, Any]]:
    import ultralytics
    from ultralytics import YOLO

    registry = {
        "YOLO": YOLO,
        "RTDETR": getattr(ultralytics, "RTDETR", None),
        "SAM": getattr(ultralytics, "SAM", None),
        "FastSAM": getattr(ultralytics, "FastSAM", None),
        "NAS": getattr(ultralytics, "NAS", None),
        "YOLOWorld": getattr(ultralytics, "YOLOWorld", None),
    }
    return ultralytics, registry


def _select_loader(model_path: str | Path, registry: dict[str, Any]) -> tuple[Any, str]:
    family = infer_model_family(model_path)
    if family == "rtdetr" and registry.get("RTDETR") is not None:
        return registry["RTDETR"], "RTDETR"
    if family == "sam" and registry.get("SAM") is not None:
        return registry["SAM"], "SAM"
    if family == "fastsam" and registry.get("FastSAM") is not None:
        return registry["FastSAM"], "FastSAM"
    if family == "nas" and registry.get("NAS") is not None:
        return registry["NAS"], "NAS"
    if family == "yolo_world" and registry.get("YOLOWorld") is not None:
        return registry["YOLOWorld"], "YOLOWorld"
    return registry["YOLO"], "YOLO"


def _infer_loaded_model_family(model_path: str | Path, model: Any) -> str:
    fallback_family = infer_model_family(model_path)
    if fallback_family != "generic":
        return fallback_family

    ckpt = getattr(model, "ckpt", None)
    if isinstance(ckpt, dict):
        train_args = ckpt.get("train_args") or {}
        inferred = infer_model_family(train_args.get("model", ""))
        if inferred != "generic":
            return inferred

    yaml_info = getattr(getattr(model, "model", None), "yaml", None)
    if isinstance(yaml_info, dict):
        inferred = infer_model_family(
            yaml_info.get("yaml_file") or yaml_info.get("yaml") or ""
        )
        if inferred != "generic":
            return inferred

    model_layers = getattr(getattr(model, "model", None), "model", None) or []
    head_name = type(model_layers[-1]).__name__.lower() if model_layers else ""
    if "26" in head_name:
        return "yolo26"
    if "12" in head_name:
        return "yolo12"
    if "10" in head_name:
        return "yolo10"
    return fallback_family


def describe_loaded_model(
    model_path: str | Path, model: Any, *, loader_name: str = ""
) -> YoloModelProfile:
    family = _infer_loaded_model_family(model_path, model)
    task_type = infer_model_task_type(model_path, model)
    source_module = str(getattr(model.__class__, "__module__", "") or "")
    notes: list[str] = []
    if is_legacy_yolo_family(family):
        notes.append(
            "旧版家族建议通过专用 runtime 训练；统一入口主要用于识别与能力判断。"
        )
    if family == "sam":
        notes.append("SAM 更偏交互式分割模型，不属于标准 YOLO 训练/验证/发布链路。")
    if family == "yolo_world":
        notes.append(
            "YOLO-World 更适合开放词汇检测，建议配合类别文本与检测任务数据集使用。"
        )

    capabilities = _capability_matrix_from_loaded_model(
        family=family, task_type=task_type, model=model
    )
    flags = capability_matrix_to_flags(capabilities)
    return YoloModelProfile(
        family=family,
        version=family_to_version(family, model_path),
        task_type=task_type,
        task_label=task_type_to_label(task_type),
        display_name=Path(str(model_path or "")).name,
        loader_name=loader_name or type(model).__name__,
        source_module=source_module,
        notes=notes,
        capabilities=capabilities,
        **flags,
    )


def _apply_external_ecosystem_bridge_capabilities_v2(
    family: str,
    task_type: str,
    runtime: Any,
    capabilities: dict[str, YoloCapability],
    model_path: str | Path | None = None,
) -> dict[str, YoloCapability]:
    if not is_external_yolo_family(family):
        return capabilities
    if not ecosystem_bridge_ready(
        family,
        task_type=task_type,
        runtime=runtime,
        model_path=model_path,
    ):
        return capabilities

    patched = dict(capabilities)
    runtime_name = getattr(runtime, "display_name", family_to_version(family))
    predict_ready = ecosystem_predict_bridge_ready(
        family,
        task_type=task_type,
        runtime=runtime,
        model_path=model_path,
    )
    predict_reason = (
        ""
        if predict_ready
        else build_ecosystem_predict_reason(
            runtime,
            task_type=task_type,
            model_path=model_path,
        )
    )
    track_ready = ecosystem_track_bridge_ready(
        family,
        task_type=task_type,
        runtime=runtime,
        model_path=model_path,
    )
    preferred_export_format = preferred_ecosystem_export_format(
        family,
        task_type=task_type,
        runtime=runtime,
        model_path=model_path,
    )
    export_ready = preferred_export_format is not None
    export_reason = (
        ""
        if export_ready
        else build_ecosystem_export_reason(
            runtime,
            task_type=task_type,
            model_path=model_path,
            export_format="onnx",
        )
    )
    patched["train"] = YoloCapability(enabled=True, reason="")
    patched["validate"] = YoloCapability(enabled=True, reason="")
    patched["predict"] = YoloCapability(enabled=predict_ready, reason=predict_reason)
    patched["track"] = YoloCapability(
        enabled=track_ready,
        reason=""
        if track_ready
        else (predict_reason or f"{runtime_name} 当前尚未接入统一跟踪桥接入口。"),
    )
    patched["export"] = YoloCapability(enabled=export_ready, reason=export_reason)
    patched["report"] = YoloCapability(enabled=True, reason="")
    patched["leaderboard"] = YoloCapability(enabled=True, reason="")
    patched["ab_test"] = YoloCapability(
        enabled=patched["validate"].enabled and patched["predict"].enabled,
        reason=""
        if patched["validate"].enabled and patched["predict"].enabled
        else patched["validate"].reason or patched["predict"].reason,
    )
    patched["release"] = YoloCapability(
        enabled=patched["predict"].enabled,
        reason="" if patched["predict"].enabled else patched["predict"].reason,
    )
    return patched


def build_capability_hint(profile: YoloModelProfile, capability: str) -> str:
    capability = _normalize_capability(capability)
    if not capability:
        return "未识别的能力类型。"
    state = profile.capabilities.get(capability)
    if state is None:
        return f"{profile.version}（{profile.task_label}）暂未声明 {capability_to_label(capability)} 能力。"
    if state.enabled:
        return f"{profile.version}（{profile.task_label}）支持{capability_to_label(capability)}。"
    return (
        state.reason
        or f"{profile.version}（{profile.task_label}）当前不支持{capability_to_label(capability)}。"
    )


def _apply_external_ecosystem_bridge_capabilities(
    family: str,
    task_type: str,
    runtime: Any,
    capabilities: dict[str, YoloCapability],
    model_path: str | Path | None = None,
) -> dict[str, YoloCapability]:
    if not is_external_yolo_family(family):
        return capabilities
    if not ecosystem_bridge_ready(
        family,
        task_type=task_type,
        runtime=runtime,
        model_path=model_path,
    ):
        return capabilities

    patched = dict(capabilities)
    runtime_name = getattr(runtime, "display_name", family_to_version(family))
    predict_ready = ecosystem_predict_bridge_ready(
        family,
        task_type=task_type,
        runtime=runtime,
        model_path=model_path,
    )
    predict_reason = (
        ""
        if predict_ready
        else build_ecosystem_predict_reason(
            runtime,
            task_type=task_type,
            model_path=model_path,
        )
    )
    track_ready = ecosystem_track_bridge_ready(
        family,
        task_type=task_type,
        runtime=runtime,
        model_path=model_path,
    )
    preferred_export_format = preferred_ecosystem_export_format(
        family,
        task_type=task_type,
        runtime=runtime,
        model_path=model_path,
    )
    export_ready = preferred_export_format is not None
    export_reason = (
        ""
        if export_ready
        else build_ecosystem_export_reason(
            runtime,
            task_type=task_type,
            model_path=model_path,
            export_format="onnx",
        )
    )
    patched["train"] = YoloCapability(enabled=True, reason="")
    patched["validate"] = YoloCapability(enabled=True, reason="")
    patched["predict"] = YoloCapability(enabled=predict_ready, reason=predict_reason)
    patched["track"] = YoloCapability(
        enabled=track_ready,
        reason=""
        if track_ready
        else (predict_reason or f"{runtime_name} 当前尚未接入统一跟踪桥接入口。"),
    )
    patched["export"] = YoloCapability(enabled=export_ready, reason=export_reason)
    patched["report"] = YoloCapability(enabled=True, reason="")
    patched["leaderboard"] = YoloCapability(enabled=True, reason="")
    patched["ab_test"] = _build_disabled_capability(
        f"{runtime_name} 当前尚未接入统一 A/B 实验桥接入口。"
    )
    patched["release"] = _build_disabled_capability(
        f"{runtime_name} 当前尚未接入统一发布桥接入口。"
    )
    return patched


def load_yolo_family_model(model_path: str | Path) -> tuple[Any, YoloModelProfile]:
    _, registry = _load_ultralytics_registry()
    loader, loader_name = _select_loader(model_path, registry)
    model = loader(str(model_path))
    return model, describe_loaded_model(model_path, model, loader_name=loader_name)


__all__ = [
    "YoloCapability",
    "YoloModelProfile",
    "build_capability_hint",
    "build_model_profile",
    "build_yolo_support_matrix",
    "build_validation_metric_cards",
    "capability_matrix_to_flags",
    "capability_to_label",
    "default_validation_metric_cards",
    "describe_loaded_model",
    "extract_validation_metrics",
    "family_to_version",
    "format_validation_summary",
    "infer_model_family",
    "infer_model_task_type",
    "infer_model_version",
    "is_external_yolo_family",
    "is_legacy_yolo_family",
    "load_yolo_family_model",
    "primary_metric_value_from_metrics",
    "profile_from_metrics",
    "support_matrix_model_specs",
    "task_prefers_directory_dataset",
    "task_type_to_label",
]

install_yolo_family_adapter_extensions(globals())
