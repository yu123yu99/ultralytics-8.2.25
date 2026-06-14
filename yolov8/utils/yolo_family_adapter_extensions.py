#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime bridge extensions for the unified YOLO family adapter."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from yolov8.utils.yolo_family_adapter import (
        YoloCapability,
        YoloModelProfile,
        _build_disabled_capability,
        _load_ultralytics_registry,
        _normalize_task,
        _select_loader,
        build_model_profile,
        describe_loaded_model,
        infer_model_family,
        infer_model_task_type,
        infer_model_version,
        is_external_yolo_family,
        is_legacy_yolo_family,
        task_type_to_label,
    )

_ADAPTER_MODULE = "yolov8.utils.yolo_family_adapter"


def _adapter_attr(name: str):
    module = sys.modules.get(_ADAPTER_MODULE)
    if module is None or not hasattr(module, name):
        raise AttributeError(f"{_ADAPTER_MODULE} has no attribute {name!r}")
    return getattr(module, name)


def install_yolo_family_adapter_extensions(namespace: dict) -> None:
    globals().update(namespace)
    _ORIGINAL_CAPABILITY_MATRIX_FROM_FAMILY = namespace["_capability_matrix_from_family"]


    def _capability_matrix_from_family_v2(
        *,
        family: str,
        task_type: str,
        runtime=None,
    ) -> dict[str, YoloCapability]:
        matrix = _ORIGINAL_CAPABILITY_MATRIX_FROM_FAMILY(
            family=family,
            task_type=task_type,
            runtime=runtime,
        )
        if not is_legacy_yolo_family(family):
            return matrix

        runtime = runtime or _adapter_attr("discover_legacy_runtime")(family)
        normalized_task = _normalize_task(task_type)
        bridge_ready = _adapter_attr("legacy_task_bridge_ready")(
            family,
            task_type=normalized_task,
            runtime=runtime,
        )
        bridge_reason = _adapter_attr("build_legacy_bridge_reason")(
            runtime,
            task_type=normalized_task,
        ) or runtime.describe()
        runtime_missing_reason = runtime.describe()
        train_enabled = bool(runtime.can_train and bridge_ready)
        validate_enabled = bool(runtime.can_val and bridge_ready)
        predict_enabled = bool(runtime.can_val and normalized_task == "detect")

        matrix["train"] = YoloCapability(
            enabled=train_enabled,
            reason="" if train_enabled else (runtime_missing_reason if not runtime.can_train else bridge_reason),
        )
        matrix["validate"] = YoloCapability(
            enabled=validate_enabled,
            reason="" if validate_enabled else (runtime_missing_reason if not runtime.can_val else bridge_reason),
        )
        matrix["predict"] = YoloCapability(
            enabled=predict_enabled,
            reason="" if predict_enabled else (
                "旧版 runtime 当前尚未接入统一推理入口。"
                if validate_enabled
                else matrix["validate"].reason or bridge_reason
            ),
        )
        matrix["track"] = YoloCapability(
            enabled=bool(normalized_task == "detect" and predict_enabled),
            reason="" if normalized_task == "detect" and predict_enabled else (
                "旧版 runtime 当前尚未接入统一跟踪入口。"
                if normalized_task == "detect"
                else f"{task_type_to_label(normalized_task)} 不适用于统一跟踪入口。"
            ),
        )
        matrix["export"] = _build_disabled_capability(f"{runtime.display_name} 旧版 runtime 当前未接入统一导出入口。")
        matrix["report"] = YoloCapability(
            enabled=validate_enabled,
            reason="" if validate_enabled else matrix["validate"].reason or "当前无法生成验证报告。",
        )
        matrix["leaderboard"] = YoloCapability(
            enabled=validate_enabled,
            reason="" if validate_enabled else matrix["validate"].reason or "当前无法进入排行榜。",
        )
        matrix["ab_test"] = YoloCapability(
            enabled=bool(validate_enabled and predict_enabled and normalized_task == "detect"),
            reason="" if validate_enabled and predict_enabled and normalized_task == "detect" else (
                "当前仅目标检测任务接入统一 A/B 实验链路。"
                if normalized_task != "detect"
                else matrix["predict"].reason or matrix["validate"].reason or "当前无法进入 A/B 实验。"
            ),
        )
        matrix["release"] = YoloCapability(
            enabled=bool(predict_enabled and normalized_task == "detect"),
            reason="" if predict_enabled and normalized_task == "detect" else (
                "当前仅目标检测任务接入统一发布链路。"
                if normalized_task != "detect"
                else matrix["predict"].reason or "当前无法用于发布。"
            ),
        )
        return matrix


    _capability_matrix_from_family = _capability_matrix_from_family_v2


    _ORIGINAL_BUILD_MODEL_PROFILE = namespace["build_model_profile"]


    def _build_model_profile_v2(model_path: str | Path, config=None) -> YoloModelProfile:
        profile = _ORIGINAL_BUILD_MODEL_PROFILE(model_path, config=config)
        if not is_legacy_yolo_family(profile.family):
            return profile

        runtime = _adapter_attr("discover_legacy_runtime")(profile.family, config=config)
        notes = list(profile.notes)
        legacy_marker = "当前 legacy runtime 仅接入旧版目标检测训练/验证链路。"
        notes = [note for note in notes if legacy_marker not in note]

        if runtime.available:
            bridge_ready = _adapter_attr("legacy_task_bridge_ready")(
                profile.family,
                task_type=profile.task_type,
                runtime=runtime,
                model_path=model_path,
            )
            if bridge_ready:
                notes.append(
                    f"{runtime.display_name} 已接入 {profile.task_label} 的 legacy 训练/验证桥接。"
                )
            else:
                reason = _adapter_attr("build_legacy_bridge_reason")(
                    runtime,
                    task_type=profile.task_type,
                    model_path=model_path,
                )
                if reason:
                    notes.append(reason)
        profile.notes = notes
        return profile


    build_model_profile = _build_model_profile_v2


    _ORIGINAL_CAPABILITY_MATRIX_FROM_FAMILY_V2 = _capability_matrix_from_family


    def _capability_matrix_from_family_v3(
        *,
        family: str,
        task_type: str,
        runtime=None,
    ) -> dict[str, YoloCapability]:
        matrix = _ORIGINAL_CAPABILITY_MATRIX_FROM_FAMILY_V2(
            family=family,
            task_type=task_type,
            runtime=runtime,
        )
        if not is_legacy_yolo_family(family):
            return matrix

        runtime = runtime or _adapter_attr("discover_legacy_runtime")(family)
        normalized_task = _normalize_task(task_type)
        predict_ready = _adapter_attr("legacy_predict_bridge_ready")(
            family,
            task_type=normalized_task,
            runtime=runtime,
        )
        predict_reason = (
            ""
            if predict_ready
            else _adapter_attr("build_legacy_predict_reason")(
                runtime,
                task_type=normalized_task,
            )
        )

        if normalized_task != "detect":
            matrix["predict"] = YoloCapability(
                enabled=predict_ready,
                reason=predict_reason or matrix["validate"].reason or runtime.describe(),
            )
            segment_track_enabled = normalized_task == "segment" and predict_ready
            matrix["track"] = YoloCapability(
                enabled=segment_track_enabled,
                reason="" if segment_track_enabled else (
                    predict_reason
                    if normalized_task == "segment"
                    else f"{task_type_to_label(normalized_task)} 不适用于统一跟踪入口。"
                ),
            )
            ab_test_enabled = bool(matrix["validate"].enabled and predict_ready)
            matrix["ab_test"] = YoloCapability(
                enabled=ab_test_enabled,
                reason="" if ab_test_enabled else (
                    matrix["predict"].reason
                    or matrix["validate"].reason
                    or "当前无法进入 A/B 实验。"
                ),
            )
            matrix["release"] = YoloCapability(
                enabled=predict_ready,
                reason="" if predict_ready else (
                    matrix["predict"].reason
                    or "当前无法用于发布。"
                ),
            )
            return matrix

        if predict_ready:
            matrix["predict"] = YoloCapability(enabled=True, reason="")
            matrix["track"] = YoloCapability(enabled=True, reason="")
            matrix["ab_test"] = YoloCapability(
                enabled=matrix["validate"].enabled,
                reason="" if matrix["validate"].enabled else matrix["validate"].reason or "当前无法进入 A/B 实验。",
            )
            matrix["release"] = YoloCapability(enabled=True, reason="")
        return matrix


    _capability_matrix_from_family = _capability_matrix_from_family_v3


    def _load_yolo_family_model_base(model_path: str | Path) -> tuple[Any, YoloModelProfile]:
        family = infer_model_family(model_path)
        if is_external_yolo_family(family):
            runtime = _adapter_attr("discover_ecosystem_runtime")(family)
            if _adapter_attr("ecosystem_predict_bridge_ready")(
                family,
                task_type=infer_model_task_type(model_path),
                runtime=runtime,
                model_path=model_path,
            ):
                adapter = _adapter_attr("create_ecosystem_predict_adapter")(runtime, model_path)
                profile = build_model_profile(model_path)
                profile.loader_name = "EcosystemPredictBridge"
                profile.source_module = runtime.root_dir
                return adapter, profile

        _, registry = _load_ultralytics_registry()
        loader, loader_name = _select_loader(model_path, registry)
        from yolov8.utils.yolo_model_cache import cache_yolo_model, get_cached_yolo_model

        cached_model = get_cached_yolo_model(model_path)
        if cached_model is not None:
            return cached_model, describe_loaded_model(model_path, cached_model, loader_name=loader_name)
        try:
            from yolov8.utils.inference_worker import run_on_inference_worker

            model = cache_yolo_model(model_path, run_on_inference_worker(loader, str(model_path)))
        except Exception as exc:
            if is_legacy_yolo_family(family):
                runtime = _adapter_attr("discover_legacy_runtime")(family)
                raise RuntimeError(
                    f"{runtime.describe()}。当前统一入口无法直接加载 {infer_model_version(model_path)} 权重：{exc}"
                ) from exc
            if is_external_yolo_family(family):
                runtime = _adapter_attr("discover_ecosystem_runtime")(family)
                if _adapter_attr("ecosystem_predict_bridge_ready")(
                    family,
                    task_type=infer_model_task_type(model_path),
                    runtime=runtime,
                    model_path=model_path,
                ):
                    adapter = _adapter_attr("create_ecosystem_predict_adapter")(runtime, model_path)
                    profile = build_model_profile(model_path)
                    profile.loader_name = "EcosystemPredictBridge"
                    profile.source_module = runtime.root_dir
                    return adapter, profile
                raise RuntimeError(
                    f"{runtime.describe()}。当前版本已识别该外部生态家族，但统一执行桥接仍在持续接入中：{exc}"
                ) from exc
            raise
        return model, describe_loaded_model(model_path, model, loader_name=loader_name)


    _ORIGINAL_LOAD_YOLO_FAMILY_MODEL = _load_yolo_family_model_base


    def load_yolo_family_model(model_path: str | Path) -> tuple[Any, YoloModelProfile]:
        family = infer_model_family(model_path)
        task_type = infer_model_task_type(model_path)
        if is_legacy_yolo_family(family):
            runtime = _adapter_attr("discover_legacy_runtime")(family)
            predict_ready = _adapter_attr("legacy_predict_bridge_ready")(
                family,
                task_type=task_type,
                runtime=runtime,
                model_path=model_path,
            )
            export_ready = _adapter_attr("legacy_export_bridge_ready")(
                family,
                task_type=task_type,
                runtime=runtime,
                model_path=model_path,
                export_format="onnx",
            )
            if predict_ready or export_ready:
                adapter = _adapter_attr("create_legacy_predict_adapter")(runtime, model_path)
                profile = build_model_profile(model_path)
                profile.loader_name = "LegacyTaskBridge"
                profile.source_module = runtime.root_dir
                return adapter, profile
        return _ORIGINAL_LOAD_YOLO_FAMILY_MODEL(model_path)


    _ORIGINAL_BUILD_MODEL_PROFILE_V2 = build_model_profile


    def _build_model_profile_v3(model_path: str | Path, config=None) -> YoloModelProfile:
        profile = _ORIGINAL_BUILD_MODEL_PROFILE_V2(model_path, config=config)
        if not is_legacy_yolo_family(profile.family) or profile.task_type == "detect":
            return profile

        runtime = _adapter_attr("discover_legacy_runtime")(profile.family, config=config)
        notes = list(profile.notes)
        predict_ready = _adapter_attr("legacy_predict_bridge_ready")(
            profile.family,
            task_type=profile.task_type,
            runtime=runtime,
            model_path=model_path,
        )
        if predict_ready:
            marker = f"{runtime.display_name} 已接入 {profile.task_label} 的 legacy 统一推理桥接。"
            if marker not in notes:
                notes.append(marker)
        else:
            reason = _adapter_attr("build_legacy_predict_reason")(
                runtime,
                task_type=profile.task_type,
                model_path=model_path,
            )
            if reason and reason not in notes:
                notes.append(reason)
        profile.notes = notes
        return profile


    build_model_profile = _build_model_profile_v3


    _ORIGINAL_CAPABILITY_MATRIX_FROM_FAMILY_V3 = _capability_matrix_from_family


    def _capability_matrix_from_family_v4(
        *,
        family: str,
        task_type: str,
        runtime=None,
    ) -> dict[str, YoloCapability]:
        matrix = _ORIGINAL_CAPABILITY_MATRIX_FROM_FAMILY_V3(
            family=family,
            task_type=task_type,
            runtime=runtime,
        )
        if not is_legacy_yolo_family(family):
            return matrix

        runtime = runtime or _adapter_attr("discover_legacy_runtime")(family)
        normalized_task = _normalize_task(task_type)
        export_ready = _adapter_attr("legacy_export_bridge_ready")(
            family,
            task_type=normalized_task,
            runtime=runtime,
            export_format="onnx",
        )
        export_reason = (
            ""
            if export_ready
            else _adapter_attr("build_legacy_export_reason")(
                runtime,
                task_type=normalized_task,
                export_format="onnx",
            )
        )
        matrix["export"] = YoloCapability(
            enabled=export_ready,
            reason=export_reason or runtime.describe(),
        )
        return matrix


    _capability_matrix_from_family = _capability_matrix_from_family_v4


    _ORIGINAL_BUILD_MODEL_PROFILE_V3 = build_model_profile


    def _build_model_profile_v4(model_path: str | Path, config=None) -> YoloModelProfile:
        profile = _ORIGINAL_BUILD_MODEL_PROFILE_V3(model_path, config=config)
        if not is_legacy_yolo_family(profile.family):
            return profile

        runtime = _adapter_attr("discover_legacy_runtime")(profile.family, config=config)
        notes = list(profile.notes)
        export_ready = _adapter_attr("legacy_export_bridge_ready")(
            profile.family,
            task_type=profile.task_type,
            runtime=runtime,
            model_path=model_path,
            export_format="onnx",
        )
        if export_ready:
            marker = f"{runtime.display_name} 已接入 {profile.task_label} 的 legacy 统一导出桥接。"
            if marker not in notes:
                notes.append(marker)
        else:
            reason = _adapter_attr("build_legacy_export_reason")(
                runtime,
                task_type=profile.task_type,
                model_path=model_path,
                export_format="onnx",
            )
            if reason and reason not in notes:
                notes.append(reason)
        profile.notes = notes
        return profile


    build_model_profile = _build_model_profile_v4

    namespace["_capability_matrix_from_family"] = _capability_matrix_from_family
    namespace["build_model_profile"] = build_model_profile
    namespace["_load_yolo_family_model_base"] = _load_yolo_family_model_base
    namespace["load_yolo_family_model"] = load_yolo_family_model
    globals()["__all__"] = ["install_yolo_family_adapter_extensions"]


__all__ = ["install_yolo_family_adapter_extensions"]
