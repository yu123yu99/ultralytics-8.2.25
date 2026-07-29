#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility facade for external YOLO ecosystem runtime bridges."""
# Split bridge facades resolve testable runtime hooks from this module.
# ruff: noqa: F401
from __future__ import annotations

from pathlib import Path
import sys

from yolov8.utils.yolo_ecosystem_runtime import EcosystemRuntimeInfo
from yolov8.utils.yolo_legacy_runtime import parse_legacy_validation_metrics
from yolov8.adapters.yolo_ecosystem_bridge_adapter import EcosystemPredictAdapterBase
from yolov8.adapters.yolo_ecosystem_bridge_results import (
    EcosystemExportResult,
    EcosystemPredictResult,
    EcosystemTrainResult,
    EcosystemValResult,
    _BridgePredictFrameResult,
)
from yolov8.adapters.yolo_ecosystem_bridge_readiness import (
    BRIDGED_ECOSYSTEM_FAMILIES,
    build_ecosystem_bridge_reason,
    ecosystem_bridge_ready,
)
from yolov8.adapters.yolo_ecosystem_bridge_training import (
    _parse_darknet_validation_metrics,
    _write_ppyoloe_config_file,
    build_ecosystem_train_command,
    build_ecosystem_val_command,
)
from yolov8.adapters.yolo_ecosystem_bridge_common import (
    _IMAGE_SUFFIXES,
    _darknet_entry_supports_gpu,
    _ecosystem_env_overrides,
    _ecosystem_project_dir,
    _ecosystem_run_name,
    _normalize_device,
    _probe_paddle2onnx_runtime,
    _resolve_darknet_cfg,
    _resolve_paddle_visible_devices,
    _resolve_ppyoloe_cfg,
    _resolve_ppyoloe_export_python,
    _resolve_runtime_relative,
    _resolve_yolor_cfg,
    _resolve_yolo_nas_variant,
    _resolve_yolox_variant,
    _normalize_external_training_outputs,
    _run_streaming_subprocess,
    _yolo_nas_uses_pretrained_coco,
)
from yolov8.adapters.yolo_ecosystem_bridge_predict import (
    _collect_prediction_images,
    _ecosystem_predict_project_dir,
    _prediction_payload_to_results,
    _resolve_darknet_names,
    _resolve_ppyoloe_export_entry,
    _resolve_ppyoloe_infer_entry,
    _resolve_yolor_detect_entry,
    _resolve_yolor_names,
    _resolve_yolo_nas_source_root,
    _resolve_yolox_demo_entry,
    _write_darknet_predict_runner as _write_darknet_predict_runner_impl,
    _write_ppyoloe_predict_config_file as _write_ppyoloe_predict_config_file_impl,
    _write_ppyoloe_predict_runner as _write_ppyoloe_predict_runner_impl,
    _write_yolo_nas_predict_runner as _write_yolo_nas_predict_runner_impl,
    _write_yolor_predict_runner as _write_yolor_predict_runner_impl,
    _write_yolox_predict_runner as _write_yolox_predict_runner_impl,
)
from yolov8.adapters.yolo_ecosystem_bridge_training_facade import (
    run_ecosystem_training,
    run_ecosystem_validation,
)
from yolov8.adapters.yolo_ecosystem_bridge_prediction_facade import (
    build_ecosystem_predict_reason,
    ecosystem_predict_bridge_ready,
    ecosystem_track_bridge_ready,
    run_ecosystem_prediction,
)
from yolov8.adapters.yolo_ecosystem_bridge_export_facade import (
    build_ecosystem_export_reason,
    ecosystem_export_bridge_ready,
    preferred_ecosystem_export_format,
    run_ecosystem_export,
)


def _write_ppyoloe_predict_config_file(*args, **kwargs):
    kwargs.setdefault("reason_builder", build_ecosystem_predict_reason)
    return _write_ppyoloe_predict_config_file_impl(*args, **kwargs)


def _write_yolor_predict_runner(*args, **kwargs):
    kwargs.setdefault("reason_builder", build_ecosystem_predict_reason)
    return _write_yolor_predict_runner_impl(*args, **kwargs)


def _write_yolox_predict_runner(*args, **kwargs):
    kwargs.setdefault("reason_builder", build_ecosystem_predict_reason)
    return _write_yolox_predict_runner_impl(*args, **kwargs)


def _write_yolo_nas_predict_runner(*args, **kwargs):
    kwargs.setdefault("reason_builder", build_ecosystem_predict_reason)
    return _write_yolo_nas_predict_runner_impl(*args, **kwargs)


def _write_darknet_predict_runner(*args, **kwargs):
    kwargs.setdefault("reason_builder", build_ecosystem_predict_reason)
    return _write_darknet_predict_runner_impl(*args, **kwargs)


def _write_ppyoloe_predict_runner(*args, **kwargs):
    kwargs.setdefault("reason_builder", build_ecosystem_predict_reason)
    return _write_ppyoloe_predict_runner_impl(*args, **kwargs)


class EcosystemPredictAdapter(EcosystemPredictAdapterBase):
    def __init__(self, runtime: EcosystemRuntimeInfo, weights: str | Path):
        super().__init__(
            runtime,
            weights,
            predict_runner=lambda: run_ecosystem_prediction,
            export_runner=lambda: run_ecosystem_export,
        )


def create_ecosystem_predict_adapter(runtime: EcosystemRuntimeInfo, weights: str | Path) -> EcosystemPredictAdapter:
    return EcosystemPredictAdapter(runtime, weights)


__all__ = [
    "BRIDGED_ECOSYSTEM_FAMILIES",
    "EcosystemPredictAdapter",
    "EcosystemExportResult",
    "EcosystemPredictResult",
    "EcosystemTrainResult",
    "EcosystemValResult",
    "build_ecosystem_bridge_reason",
    "build_ecosystem_export_reason",
    "build_ecosystem_predict_reason",
    "build_ecosystem_train_command",
    "build_ecosystem_val_command",
    "create_ecosystem_predict_adapter",
    "ecosystem_bridge_ready",
    "ecosystem_export_bridge_ready",
    "ecosystem_predict_bridge_ready",
    "ecosystem_track_bridge_ready",
    "preferred_ecosystem_export_format",
    "run_ecosystem_export",
    "run_ecosystem_prediction",
    "run_ecosystem_training",
    "run_ecosystem_validation",
]
