#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Legacy YOLO train/validate/predict/export execution helpers."""
from __future__ import annotations

from pathlib import Path
import os
import re
import subprocess
import sys
from typing import Any, Callable

from yolov8.utils.yolo_legacy_runtime_commands import (
    _legacy_run_name,
    build_legacy_train_command,
    build_legacy_val_command,
)
from yolov8.utils.yolo_legacy_runtime_common import _infer_legacy_task_type
from yolov8.utils.yolo_legacy_runtime_export import (
    legacy_export_project_dir as _legacy_export_project_dir,
    legacy_export_suffixes as _legacy_export_suffixes,
)
from yolov8.utils.yolo_legacy_runtime_metrics import parse_legacy_validation_metrics
from yolov8.utils.yolo_legacy_runtime_predict import legacy_predict_project_dir as _legacy_predict_project_dir
from yolov8.utils.yolo_legacy_runtime_results import (
    LegacyExportResult,
    LegacyPredictResult,
    LegacyRuntimeInfo,
    LegacyTrainResult,
    LegacyValResult,
)

_EPOCH_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s+")


def _facade():
    return sys.modules["yolov8.utils.yolo_legacy_runtime"]


def _run_streaming_subprocess(
    command: list[str],
    *,
    cwd: str,
    on_line: Callable[[str], None] | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> str:
    env = os.environ.copy()
    existing_path = env.get("PYTHONPATH", "").strip()
    env["PYTHONPATH"] = cwd if not existing_path else f"{cwd}{os.pathsep}{existing_path}"
    env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    captured: list[str] = []
    try:
        assert process.stdout is not None
        for raw_line in process.stdout:
            if stop_check is not None and stop_check():
                process.terminate()
                raise RuntimeError("训练/验证已被用户中止")
            line = raw_line.rstrip("\n")
            captured.append(line)
            if on_line is not None:
                on_line(line)
        return_code = process.wait()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    output = "\n".join(captured)
    if return_code != 0:
        raise RuntimeError(output or f"legacy runtime 进程退出码异常：{return_code}")
    return output


def run_legacy_training(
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
    on_line: Callable[[str], None] | None = None,
    on_epoch: Callable[[int, int], None] | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> LegacyTrainResult:
    command, save_dir = build_legacy_train_command(
        runtime,
        weights=weights,
        data=data,
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        device=device,
        resume=resume,
        run_name=run_name,
        project_dir=project_dir,
        cfg=cfg,
        hyp=hyp,
        workers=workers,
    )

    def forward_line(line: str) -> None:
        if on_line is not None:
            on_line(line)
        if on_epoch is not None:
            match = _EPOCH_RE.match(line)
            if match:
                on_epoch(int(match.group(1)) + 1, int(match.group(2)) + 1)

    stdout = _facade()._run_streaming_subprocess(
        command,
        cwd=runtime.root_dir,
        on_line=forward_line,
        stop_check=stop_check,
    )
    return LegacyTrainResult(save_dir=save_dir, stdout=stdout, command=command)


def run_legacy_validation(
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
    on_line: Callable[[str], None] | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> LegacyValResult:
    command, _ = build_legacy_val_command(
        runtime,
        weights=weights,
        data=data,
        imgsz=imgsz,
        batch=batch,
        device=device,
        run_name=run_name,
        project_dir=project_dir,
        cfg=cfg,
        workers=workers,
    )
    stdout = _facade()._run_streaming_subprocess(
        command,
        cwd=runtime.root_dir,
        on_line=on_line,
        stop_check=stop_check,
    )
    metrics = parse_legacy_validation_metrics(stdout, task_type=_infer_legacy_task_type(weights))
    return LegacyValResult(metrics=metrics, stdout=stdout, command=command)


def run_legacy_prediction(
    runtime: LegacyRuntimeInfo,
    *,
    weights: str,
    source: str | Path | list[str] | tuple[str, ...],
    imgsz: int,
    conf: float,
    iou: float,
    device: str,
    save: bool = False,
    run_name: str = "",
    project_dir: str = "",
    on_line: Callable[[str], None] | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> LegacyPredictResult:
    task_type = _infer_legacy_task_type(weights)
    if not _facade().legacy_predict_bridge_ready(runtime.family, task_type=task_type, runtime=runtime, model_path=weights):
        raise RuntimeError(_facade().build_legacy_predict_reason(runtime, task_type=task_type, model_path=weights))

    images = _facade()._collect_legacy_prediction_images(source)
    project = project_dir or _legacy_predict_project_dir(task_type)
    name = run_name or _legacy_run_name(weights, "legacy_predict")
    all_results: list[Any] = []
    combined_stdout: list[str] = []
    last_command: list[str] = []

    for index, image_path in enumerate(images, 1):
        item_name = f"{name}_{index:03d}"
        if task_type == "classify":
            command, output_json = _facade()._write_legacy_classify_predict_runner(
                runtime=runtime,
                weights=weights,
                image_path=image_path,
                imgsz=imgsz,
                device=device,
                save=save,
                project_dir=project,
                run_name=item_name,
            )
        else:
            command, output_json = _facade()._write_legacy_detect_like_predict_runner(
                runtime=runtime,
                weights=weights,
                image_path=image_path,
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                device=device,
                save=save,
                task_type=task_type,
                project_dir=project,
                run_name=item_name,
            )
        stdout = _facade()._run_streaming_subprocess(
            command,
            cwd=runtime.root_dir,
            on_line=on_line,
            stop_check=stop_check,
        )
        output_path = Path(output_json)
        if not output_path.exists():
            raise RuntimeError(f"{runtime.display_name} 推理桥未生成标准预测结果：{output_json}")
        import json

        payload = json.loads(output_path.read_text(encoding="utf-8"))
        all_results.extend(_facade()._legacy_prediction_payload_to_results(payload))
        combined_stdout.append(stdout)
        last_command = command

    return LegacyPredictResult(
        results=all_results,
        stdout="\n".join(part for part in combined_stdout if part),
        command=last_command,
    )


def run_legacy_export(
    runtime: LegacyRuntimeInfo,
    *,
    weights: str,
    imgsz: int,
    export_format: str,
    device: str,
    half: bool = False,
    run_name: str = "",
    project_dir: str = "",
    on_line: Callable[[str], None] | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> LegacyExportResult:
    task_type = _infer_legacy_task_type(weights)
    normalized_format = str(export_format or "onnx").strip().lower()
    if not _facade().legacy_export_bridge_ready(
        runtime.family,
        task_type=task_type,
        runtime=runtime,
        model_path=weights,
        export_format=normalized_format,
    ):
        raise RuntimeError(
            _facade().build_legacy_export_reason(
                runtime,
                task_type=task_type,
                model_path=weights,
                export_format=normalized_format,
            )
        )

    project = project_dir or _legacy_export_project_dir(task_type)
    name = run_name or _legacy_run_name(weights, f"legacy_export_{normalized_format}")
    command, output_json = _facade()._write_legacy_export_runner(
        runtime=runtime,
        weights=weights,
        imgsz=imgsz,
        export_format=normalized_format,
        device=device,
        half=half,
        project_dir=project,
        run_name=name,
    )
    stdout = _facade()._run_streaming_subprocess(
        command,
        cwd=runtime.root_dir,
        on_line=on_line,
        stop_check=stop_check,
    )
    import json

    payload = json.loads(Path(output_json).read_text(encoding="utf-8"))
    artifacts = [str(item) for item in list(payload.get("artifacts") or []) if str(item).strip()]
    suffixes = _legacy_export_suffixes(normalized_format)
    for artifact in artifacts:
        path = Path(artifact)
        if path.is_file() and any(path.name.lower().endswith(suffix.lower()) for suffix in suffixes):
            return LegacyExportResult(path=str(path.resolve()), stdout=stdout, command=command)
    raise RuntimeError(f"{runtime.display_name} legacy 导出桥未生成 {normalized_format} 导出产物。")
