#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""统一 YOLO 验证入口。"""
from __future__ import annotations

import argparse
import json
import os
import logging
from pathlib import Path
from typing import Any

from yolov8.core.interfaces import AbstractEvaluator
from yolov8.core.setup import get_config
from yolov8.utils.common.path import get_path_helper
from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.dataset_registry import resolve_active_dataset_config
from yolov8.utils.device_resolution import resolve_validation_device
from yolov8.utils.yolo_family_adapter import (
    extract_validation_metrics,
    infer_model_family,
    infer_model_task_type,
    load_yolo_family_model,
    task_type_to_label,
)
from yolov8.adapters.yolo_ecosystem_bridge import run_ecosystem_validation
from yolov8.utils.yolo_ecosystem_runtime import (
    EXTERNAL_YOLO_FAMILIES,
    discover_ecosystem_runtime,
)

logger = logging.getLogger(__name__)


def _get_first_config_value(config: Any, *keys: str, default: Any = None) -> Any:
    for key in keys:
        try:
            value = config.get(key, None)
        except TypeError as exc:
            logger.debug(f"config lookup failed for {key}: {exc}", exc_info=True)
            value = None
        if value not in (None, ""):
            return value
    try:
        from yolov8.utils.common.env_config import get_config_manager

        fallback_config = get_config_manager()
        if fallback_config is not config:
            for key in keys:
                value = fallback_config.get(key, None)
                if value not in (None, ""):
                    return value
    except Exception as exc:
        logger.debug(f"fallback validation config lookup failed for keys={keys}: {exc}", exc_info=True)
    return default


def _override_or_config(kwargs: dict[str, Any], key: str, config: Any, *config_keys: str) -> Any:
    if kwargs.get(key) is not None:
        return kwargs[key]
    return _get_first_config_value(config, *config_keys)


def build_validation_params(config: Any, eval_data: str, **kwargs) -> dict[str, Any]:
    device = _override_or_config(
        kwargs,
        "device",
        config,
        "validation.device",
        "training.device",
        "prediction.device",
        "system.device",
    )
    params = {
        "data": eval_data,
        "imgsz": _override_or_config(kwargs, "imgsz", config, "validation.imgsz", "training.imgsz"),
        "batch": _override_or_config(kwargs, "batch", config, "validation.batch", "training.batch_size", "training.batch"),
        "device": resolve_validation_device(device, cuda_available=kwargs.get("cuda_available")),
        "conf": _override_or_config(kwargs, "conf", config, "validation.conf", "prediction.conf"),
        "iou": _override_or_config(kwargs, "iou", config, "validation.iou", "prediction.iou"),
        "plots": (
            kwargs["plots"]
            if kwargs.get("plots") is not None
            else bool(_get_first_config_value(config, "validation.plots"))
        ),
        "save_json": (
            kwargs["save_json"]
            if kwargs.get("save_json") is not None
            else bool(_get_first_config_value(config, "validation.save_json"))
        ),
    }
    optional_keys = {
        "workers": ("validation.workers", "training.workers"),
        "project": ("validation.project",),
        "name": ("validation.name",),
        "exist_ok": ("validation.exist_ok",),
    }
    for output_key, config_keys in optional_keys.items():
        value = kwargs.get(output_key)
        if value is None:
            for config_key in config_keys:
                try:
                    value = config.get(config_key, None)
                except TypeError:
                    value = None
                if value is not None:
                    break
        if value is None:
            continue
        if output_key == "workers":
            value = int(value)
        elif output_key == "exist_ok":
            value = bool(value)
        params[output_key] = value
    return params


class YOLOValidator(AbstractEvaluator):
    """任务感知的统一验证器。"""

    def __init__(self, config_manager: Any = None):
        self.config = config_manager or get_config()
        self.logger = get_logger(__name__)
        self.path_helper = get_path_helper()

    def evaluate(self, model_path: str, data_config: str | None = None, **kwargs) -> dict[str, float]:
        self.logger.info(f"Starting evaluation for model: {model_path}")
        family = infer_model_family(model_path)
        task_type = infer_model_task_type(model_path)

        if family in EXTERNAL_YOLO_FAMILIES:
            runtime = discover_ecosystem_runtime(family, config=self.config)
            if not runtime.can_val:
                raise RuntimeError(runtime.describe())
            if task_type != "detect":
                raise RuntimeError(f"{runtime.display_name} 当前仅接入 detect 验证桥接。")
            eval_data = data_config or resolve_active_dataset_config(config=self.config)
            if not eval_data:
                raise ValueError("未配置验证数据集，请先在通用数据集页注册并设为默认，或传入 data.yaml。")
            eval_params = build_validation_params(self.config, eval_data, **kwargs)
            result = run_ecosystem_validation(
                runtime,
                weights=model_path,
                data=eval_data,
                imgsz=eval_params["imgsz"],
                batch=eval_params["batch"],
                device=eval_params["device"],
                on_line=lambda line: self.logger.info(f"[ecosystem-val] {line}"),
            )
            metrics = {
                **result.metrics,
                "task_type": "detect",
                "task_label": task_type_to_label("detect"),
                "family": family,
                "version": runtime.display_name,
                "primary_metric_label": "mAP50",
                "display_metrics": [
                    ("mAP50", result.metrics.get("mAP50", 0.0)),
                    ("mAP50-95", result.metrics.get("mAP50-95", 0.0)),
                    ("Precision", result.metrics.get("Precision", 0.0)),
                    ("Recall", result.metrics.get("Recall", 0.0)),
                ],
            }
            self.logger.info(f"Evaluation results: {metrics}")
            return metrics

        model, profile = load_yolo_family_model(model_path)
        if not profile.supports_val:
            raise RuntimeError(profile.capability_reason("validate") or "当前模型不支持统一验证入口。")

        eval_data = data_config or resolve_active_dataset_config(config=self.config)
        if not eval_data:
            raise ValueError("未配置验证数据集，请先在通用数据集页注册并设为默认，或传入 data.yaml。")
        eval_params = build_validation_params(self.config, eval_data, **kwargs)

        try:
            metrics_obj = model.val(**eval_params)
            results = extract_validation_metrics(
                metrics_obj,
                task_type=profile.task_type,
                family=profile.family,
                version=profile.version,
            )
            self.logger.info(f"Evaluation results: {results}")
            return results
        except Exception as exc:
            self.logger.error(f"Validation failed: {exc}")
            raise

    def save_report(self, metrics: dict[str, float], output_path: str) -> None:
        self.logger.info(f"Saving evaluation report to: {output_path}")
        ext = os.path.splitext(output_path)[1].lower()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        if ext == ".json":
            with open(output_path, "w", encoding="utf-8") as fh:
                json.dump(metrics, fh, indent=4, ensure_ascii=False)
            return

        display_metrics = metrics.get("display_metrics", [])
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write("# YOLO 验证报告\n\n")
            fh.write(f"- 任务类型: {metrics.get('task_label', metrics.get('task_type', '-'))}\n")
            fh.write(f"- 模型家族: {metrics.get('version', metrics.get('family', '-'))}\n")
            fh.write(f"- 主指标: {metrics.get('primary_metric_label', 'mAP50')}\n")
            for label, value in display_metrics:
                if value is None:
                    continue
                fh.write(f"- {label}: {float(value):.4f}\n")


def main():
    parser = argparse.ArgumentParser(description="YOLO Model Validation Script")
    parser.add_argument("--model", type=str, required=True, help="Path to weights (.pt)")
    parser.add_argument("--data", type=str, help="Path to data.yaml")
    parser.add_argument("--imgsz", type=int, default=None, help="Image size")
    parser.add_argument("--report", type=str, help="Output path for report (.json or .md)")

    args = parser.parse_args()

    validator = YOLOValidator()
    eval_kwargs = {}
    if args.imgsz is not None:
        eval_kwargs["imgsz"] = args.imgsz
    metrics = validator.evaluate(args.model, data_config=args.data, **eval_kwargs)

    if args.report:
        validator.save_report(metrics, args.report)
    else:
        print("\nFinal Metrics:", metrics)


if __name__ == "__main__":
    main()
