#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Batch auto-labeling pipeline driven by the unified configuration layer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2

if __package__ is None:
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from yolov8.core.inference.inference_engine import InferenceEngine
from yolov8.utils.common_init import init_common_modules


def _config_value(config: Any, key: str, default: Any = None) -> Any:
    getter = getattr(config, "get", None)
    if callable(getter):
        try:
            return getter(key, default=default)
        except TypeError:
            return getter(key, default)
    return default


def _load_defaults() -> tuple[Any, Any, Any, dict[str, Any]]:
    config, logger, path_helper = init_common_modules()
    defaults = {
        "input_dir": _config_value(
            config,
            "tools.auto_label.default_input_dir",
            str(path_helper.get_images_dir(create=False)),
        ),
        "output_dir": _config_value(
            config,
            "tools.auto_label.default_output_dir",
            str(path_helper.get_labels_dir(create=True)),
        ),
        "model_path": _config_value(
            config,
            "tools.auto_label.default_model",
            str(path_helper.get_model_path("predict")),
        ),
        "conf": _config_value(config, "tools.auto_label.conf_threshold", _config_value(config, "prediction.conf")),
        "iou": _config_value(config, "tools.auto_label.iou_threshold", _config_value(config, "prediction.iou")),
        "imgsz": _config_value(config, "tools.auto_label.imgsz", _config_value(config, "model.imgsz")),
        "device": _config_value(config, "tools.auto_label.device", _config_value(config, "prediction.device")),
        "image_extensions": set(_config_value(config, "data_pipeline.image.extensions") or []),
    }
    return config, logger, path_helper, defaults


def run_auto_label(
    input_dir: str | None = None,
    output_dir: str | None = None,
    model_path: str | None = None,
    conf_thres: float | None = None,
    iou_thres: float | None = None,
    imgsz: int | None = None,
    device: str | None = None,
) -> dict[str, int]:
    config, logger, _path_helper, defaults = _load_defaults()

    resolved_input = Path(input_dir or defaults["input_dir"])
    resolved_output = Path(output_dir or defaults["output_dir"])
    resolved_model = str(model_path or defaults["model_path"])
    resolved_conf = float(conf_thres if conf_thres is not None else defaults["conf"])
    resolved_iou = float(iou_thres if iou_thres is not None else defaults["iou"])
    resolved_imgsz = int(imgsz if imgsz is not None else defaults["imgsz"])
    resolved_device = str(device or defaults["device"])
    supported_exts = {str(ext).lower() for ext in defaults["image_extensions"]}

    if not resolved_input.exists():
        logger.error(f"auto-label input directory does not exist: {resolved_input}")
        return {"total": 0, "labeled": 0, "empty": 0, "failed": 0}

    resolved_output.mkdir(parents=True, exist_ok=True)
    logger.info(f"auto-label output directory ready: {resolved_output}")
    logger.info(
        "auto-label model=%s conf=%s iou=%s imgsz=%s device=%s",
        resolved_model,
        resolved_conf,
        resolved_iou,
        resolved_imgsz,
        resolved_device,
    )

    try:
        engine = InferenceEngine(config)
        engine.load_model(resolved_model)
    except Exception as exc:
        logger.error(f"auto-label model load failed: {exc} model={resolved_model}", exc_info=True)
        return {"total": 0, "labeled": 0, "empty": 0, "failed": 0}

    image_files = [
        path for path in resolved_input.iterdir() if path.is_file() and path.suffix.lower() in supported_exts
    ]
    total_images = len(image_files)
    logger.info(f"auto-label found {total_images} images under {resolved_input}")

    stats = {"total": total_images, "labeled": 0, "empty": 0, "failed": 0}
    for index, image_file in enumerate(image_files, 1):
        txt_path = resolved_output / f"{image_file.stem}.txt"
        try:
            img_data = import_numpy().fromfile(str(image_file), dtype=import_numpy().uint8)
            img = cv2.imdecode(img_data, -1)
            if img is None:
                raise ValueError("cv2.imdecode returned None")

            img_h, img_w = img.shape[:2]
            results = engine.predict(
                source=img,
                conf=resolved_conf,
                iou=resolved_iou,
                imgsz=resolved_imgsz,
                device=resolved_device,
            )

            lines: list[str] = []
            if results and getattr(results, "detections", None):
                for det in results.detections:
                    cx = ((det.x1 + det.x2) / 2) / float(img_w)
                    cy = ((det.y1 + det.y2) / 2) / float(img_h)
                    width = (det.x2 - det.x1) / float(img_w)
                    height = (det.y2 - det.y1) / float(img_h)
                    lines.append(
                        f"{det.class_id} "
                        f"{max(0.0, min(1.0, cx)):.6f} "
                        f"{max(0.0, min(1.0, cy)):.6f} "
                        f"{max(0.0, min(1.0, width)):.6f} "
                        f"{max(0.0, min(1.0, height)):.6f}"
                    )

            txt_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
            if lines:
                stats["labeled"] += 1
                logger.info(f"[{index}/{total_images}] auto-label wrote {len(lines)} boxes for {image_file.name}")
            else:
                stats["empty"] += 1
                logger.info(f"[{index}/{total_images}] auto-label wrote empty label for {image_file.name}")
        except Exception as exc:
            stats["failed"] += 1
            logger.warning(f"auto-label failed for image={image_file} error={exc}", exc_info=True)

    logger.info(f"auto-label finished: {stats}")
    return stats


def import_numpy():
    import numpy as np

    return np


def main() -> int:
    _config, _logger, _path_helper, defaults = _load_defaults()
    parser = argparse.ArgumentParser(description="YOLOv8 batch auto-label tool")
    parser.add_argument("--input", "-i", type=str, default=defaults["input_dir"])
    parser.add_argument("--output", "-o", type=str, default=defaults["output_dir"])
    parser.add_argument("--model", "-m", type=str, default=defaults["model_path"])
    parser.add_argument("--conf", "-c", type=float, default=float(defaults["conf"]))
    parser.add_argument("--iou", type=float, default=float(defaults["iou"]))
    parser.add_argument("--imgsz", type=int, default=int(defaults["imgsz"]))
    parser.add_argument("--device", type=str, default=str(defaults["device"]))
    args = parser.parse_args()

    result = run_auto_label(
        input_dir=args.input,
        output_dir=args.output,
        model_path=args.model,
        conf_thres=args.conf,
        iou_thres=args.iou,
        imgsz=args.imgsz,
        device=args.device,
    )
    return 1 if result.get("failed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
