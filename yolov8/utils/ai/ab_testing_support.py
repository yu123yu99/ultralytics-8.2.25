"""Low-level validation, inference, metric, and report helpers for A/B tests."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import uuid
from collections import deque
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from yolov8.utils.ai.ab_testing_types import ModelVariant
from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    load_filesystem_retry_settings,
    retry_filesystem_access_error,
)
from yolov8.utils.common.path import get_path_helper
from yolov8.utils.inference_config import build_inference_params


_SAFE_ID = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9_.-]{0,126}[A-Za-z0-9])?$")
_WINDOWS_RESERVED_IDS = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{index}" for index in range(1, 10)}
    | {f"LPT{index}" for index in range(1, 10)}
)


def close_model(model: Any) -> None:
    close = getattr(model, "close", None)
    if callable(close):
        close()


def percentile(values: deque[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return float(ordered[index])


def confidence_values(results: Any) -> list[float]:
    try:
        if results is None:
            return []
        confidences: list[float] = []
        for result in list(results):
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            values = getattr(boxes, "conf", None)
            if values is not None:
                for method in ("detach", "cpu"):
                    operation = getattr(values, method, None)
                    if callable(operation):
                        values = operation()
                to_list = getattr(values, "tolist", None)
                if callable(to_list):
                    values = to_list()
                confidences.extend(float(value) for value in values)
            else:
                confidences.extend(float(box.conf[0]) for box in boxes)
        return confidences
    except Exception:
        return []


def positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} 必须为正整数")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} 必须为正整数") from exc
    if not math.isfinite(numeric) or not numeric.is_integer() or numeric <= 0:
        raise ValueError(f"{label} 必须为正整数")
    return int(numeric)


def validate_id(value: str, label: str) -> str:
    normalized = str(value).strip()
    if not _SAFE_ID.fullmatch(normalized):
        raise ValueError(
            f"{label} 必须以字母或数字开头和结尾，且只能包含字母、数字、点、下划线和连字符"
        )
    if normalized.split(".", 1)[0].upper() in _WINDOWS_RESERVED_IDS:
        raise ValueError(f"{label} 不能使用 Windows 保留名称: {normalized}")
    return normalized


def validated_model_path(model_path: str) -> str:
    path = Path(str(model_path)).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"模型文件不存在: {path}")
    return str(path)


def validate_variants(variants: list[ModelVariant]) -> list[ModelVariant]:
    if len(variants) < 2:
        raise ValueError("A/B 测试至少需要两个模型变体")
    normalized: list[ModelVariant] = []
    model_ids: set[str] = set()
    model_paths: set[str] = set()
    total_weight = 0.0
    for variant in variants:
        model_id = validate_id(variant.model_id, "model_id")
        model_path = validated_model_path(variant.model_path)
        model_path_key = os.path.normcase(model_path)
        if isinstance(variant.weight, bool):
            raise ValueError(f"模型 {model_id} 的流量权重必须为有限正数")
        weight = float(variant.weight)
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"模型 {model_id} 的流量权重必须为有限正数")
        if model_id in model_ids:
            raise ValueError(f"模型 ID 重复: {model_id}")
        if model_path_key in model_paths:
            raise ValueError("A/B 测试不能使用同一个模型文件作为多个变体")
        model_ids.add(model_id)
        model_paths.add(model_path_key)
        total_weight += weight
        normalized.append(
            replace(
                variant,
                model_id=model_id,
                model_path=model_path,
                weight=weight,
                metadata=dict(variant.metadata),
            )
        )
    if not math.isfinite(total_weight) or total_weight <= 0:
        raise ValueError("A/B 流量权重总和必须为有限正数")
    return [replace(item, weight=item.weight / total_weight) for item in normalized]


def build_prediction_params(
    config_manager: Any,
    *,
    conf: float | None,
    iou: float | None,
    device: Any | None,
    imgsz: int | None,
    half: bool | None,
) -> dict[str, Any]:
    prediction = build_inference_params(
        config_manager,
        conf=conf,
        iou=iou,
        device=device,
        imgsz=imgsz,
        half=half,
    )
    for threshold_name in ("conf", "iou"):
        if isinstance(prediction[threshold_name], bool):
            raise ValueError(f"A/B 推理 {threshold_name} 必须位于 0 到 1 之间")
        threshold = float(prediction[threshold_name])
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError(f"A/B 推理 {threshold_name} 必须位于 0 到 1 之间")
        prediction[threshold_name] = threshold
    prediction["imgsz"] = positive_int(prediction.get("imgsz"), "A/B 推理 imgsz")
    if str(prediction.get("device", "")).strip().lower() == "auto":
        prediction.pop("device", None)
    max_det = config_manager.get("prediction.max_det", None)
    if max_det not in (None, ""):
        prediction["max_det"] = positive_int(max_det, "A/B 推理 max_det")
    prediction["verbose"] = False
    return prediction


def write_report(
    logger: logging.Logger,
    report_directory: str,
    test_id: str,
    report: dict[str, Any],
    filesystem_retry_settings: FilesystemRetrySettings | None = None,
) -> Path | None:
    retry_settings = filesystem_retry_settings or load_filesystem_retry_settings()
    temp_path: Path | None = None
    try:
        report_dir = Path(report_directory).expanduser()
        if not report_dir.is_absolute():
            report_dir = get_path_helper().base_dir / report_dir
        report_dir = report_dir.resolve()
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / f"{test_id}.json"
        temp_path = report_dir / f".{test_id}.{uuid.uuid4().hex}.tmp"
        temp_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        retry_filesystem_access_error(
            lambda: temp_path.replace(report_path),
            retry_settings,
        )
        return report_path
    except Exception:
        logger.exception("生成 A/B 测试报告失败: %s", test_id)
        return None
    finally:
        if temp_path is not None and temp_path.exists():
            try:
                retry_filesystem_access_error(temp_path.unlink, retry_settings)
            except OSError:
                logger.debug("清理 A/B 临时报告失败: %s", temp_path)


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


__all__ = [
    "build_prediction_params",
    "close_model",
    "confidence_values",
    "percentile",
    "positive_int",
    "utc_timestamp",
    "validate_id",
    "validate_variants",
    "validated_model_path",
    "write_report",
]
