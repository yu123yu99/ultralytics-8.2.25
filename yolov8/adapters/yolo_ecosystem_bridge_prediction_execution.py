#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Execution orchestration for external YOLO ecosystem prediction bridges."""
from __future__ import annotations

from pathlib import Path
import json
from typing import Any, Callable

from yolov8.utils.yolo_ecosystem_runtime import EcosystemRuntimeInfo
from yolov8.adapters.yolo_ecosystem_bridge_results import EcosystemPredictResult


def execute_ecosystem_prediction(
    runtime: EcosystemRuntimeInfo,
    *,
    weights: str,
    source: str,
    imgsz: int,
    conf: float,
    iou: float,
    device: str,
    save: bool = False,
    run_name: str = "",
    project_dir: str = "",
    on_line: Callable[[str], None] | None = None,
    stop_check: Callable[[], bool] | None = None,
    predict_ready: Callable[..., bool],
    predict_reason: Callable[..., str],
    collect_images: Callable[[Any], list[str]],
    predict_project_dir_factory: Callable[[], str],
    run_name_factory: Callable[[str, str], str],
    yolor_writer: Callable[..., tuple[list[str], str]],
    yolox_writer: Callable[..., tuple[list[str], str]],
    yolo_nas_writer: Callable[..., tuple[list[str], str]],
    darknet_writer: Callable[..., tuple[list[str], str]],
    ppyoloe_writer: Callable[..., tuple[list[str], str]],
    stream_runner: Callable[..., str],
    env_overrides_builder: Callable[..., dict[str, str]],
    payload_converter: Callable[[dict[str, Any]], list[Any]],
) -> EcosystemPredictResult:
    del save
    family = str(runtime.family or "").strip().lower()
    if not predict_ready(
        family,
        task_type="detect",
        runtime=runtime,
        model_path=weights,
    ):
        raise RuntimeError(predict_reason(runtime, model_path=weights))

    images = collect_images(source)
    project = project_dir or predict_project_dir_factory()
    name = run_name or run_name_factory(weights, "ecosystem_predict")
    all_results: list[Any] = []
    combined_stdout: list[str] = []
    last_command: list[str] = []

    for index, image_path in enumerate(images, 1):
        item_name = f"{name}_{index:03d}"
        if family == "yolor":
            command, output_json = yolor_writer(
                runtime=runtime,
                weights=weights,
                image_path=image_path,
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                device=device,
                project_dir=project,
                run_name=item_name,
            )
        elif family == "yolox":
            command, output_json = yolox_writer(
                runtime=runtime,
                weights=weights,
                image_path=image_path,
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                device=device,
                project_dir=project,
                run_name=item_name,
            )
        elif family == "yolo_nas":
            command, output_json = yolo_nas_writer(
                runtime=runtime,
                weights=weights,
                image_path=image_path,
                conf=conf,
                iou=iou,
                device=device,
                project_dir=project,
                run_name=item_name,
            )
        elif family in {"yolov3", "yolov4"}:
            command, output_json = darknet_writer(
                runtime=runtime,
                weights=weights,
                image_path=image_path,
                conf=conf,
                device=device,
                project_dir=project,
                run_name=item_name,
            )
        elif family == "ppyoloe":
            command, output_json = ppyoloe_writer(
                runtime=runtime,
                weights=weights,
                image_path=image_path,
                conf=conf,
                device=device,
                project_dir=project,
                run_name=item_name,
            )
        else:
            raise RuntimeError(f"{runtime.display_name} 当前尚未接入统一推理桥。")

        stdout = stream_runner(
            command,
            cwd=runtime.root_dir,
            on_line=on_line,
            stop_check=stop_check,
            env_overrides=env_overrides_builder(family, device, runtime),
        )
        output_path = Path(output_json)
        if not output_path.exists():
            raise RuntimeError(f"{runtime.display_name} 推理桥未生成标准预测结果：{output_json}")
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        all_results.extend(payload_converter(payload))
        combined_stdout.append(stdout)
        last_command = command

    return EcosystemPredictResult(
        results=all_results,
        stdout="\n".join(part for part in combined_stdout if part),
        command=last_command,
    )


__all__ = ["execute_ecosystem_prediction"]
