"""Prediction facade functions for external YOLO runtimes."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from yolov8.utils.yolo_ecosystem_runtime import EcosystemRuntimeInfo
from yolov8.adapters.yolo_ecosystem_bridge_prediction_execution import execute_ecosystem_prediction
from yolov8.adapters.yolo_ecosystem_bridge_results import EcosystemPredictResult
from yolov8.adapters.yolo_ecosystem_bridge_readiness import BRIDGED_ECOSYSTEM_FAMILIES
from yolov8.adapters.yolo_ecosystem_bridge_common import (
    _ecosystem_env_overrides,
    _ecosystem_run_name,
    _normalize_device,
    _resolve_darknet_cfg,
    _resolve_ppyoloe_cfg,
    _resolve_yolor_cfg,
    _resolve_yolo_nas_variant,
    _resolve_yolox_variant,
    _run_streaming_subprocess as _default_run_streaming_subprocess,
)
from yolov8.adapters.yolo_ecosystem_bridge_predict import (
    _collect_prediction_images,
    _ecosystem_predict_project_dir,
    _prediction_payload_to_results,
    _resolve_ppyoloe_infer_entry,
    _resolve_yolor_detect_entry,
    _resolve_yolo_nas_source_root,
    _resolve_yolox_demo_entry,
)


def _bridge_attr(name: str, default):
    import sys

    bridge = sys.modules.get("yolov8.adapters.yolo_ecosystem_bridge")
    return getattr(bridge, name, default) if bridge is not None else default


def _run_streaming_subprocess(*args, **kwargs):
    current = _bridge_attr("_run_streaming_subprocess", _default_run_streaming_subprocess)
    if current is not _run_streaming_subprocess:
        return current(*args, **kwargs)
    return _default_run_streaming_subprocess(*args, **kwargs)


def _write_yolor_predict_runner(*args, **kwargs):
    return _bridge_attr("_write_yolor_predict_runner", None)(*args, **kwargs)


def _write_yolox_predict_runner(*args, **kwargs):
    return _bridge_attr("_write_yolox_predict_runner", None)(*args, **kwargs)


def _write_yolo_nas_predict_runner(*args, **kwargs):
    return _bridge_attr("_write_yolo_nas_predict_runner", None)(*args, **kwargs)


def _write_darknet_predict_runner(*args, **kwargs):
    return _bridge_attr("_write_darknet_predict_runner", None)(*args, **kwargs)


def _write_ppyoloe_predict_runner(*args, **kwargs):
    return _bridge_attr("_write_ppyoloe_predict_runner", None)(*args, **kwargs)


def ecosystem_predict_bridge_ready(
    family: str | None,
    *,
    task_type: str | None = "detect",
    runtime: EcosystemRuntimeInfo | None = None,
    model_path: str | Path | None = None,
) -> bool:
    normalized_family = str(family or "").strip().lower()
    normalized_task = str(task_type or "detect").strip().lower()
    if normalized_task != "detect":
        return False
    if normalized_family not in BRIDGED_ECOSYSTEM_FAMILIES:
        return False
    if runtime is None:
        return normalized_family in {"yolor", "yolox", "yolo_nas", "yolov3", "yolov4", "ppyoloe"}
    if not runtime.available:
        return False
    if normalized_family == "yolor":
        return bool(_resolve_yolor_detect_entry(runtime)) and bool(
            _resolve_yolor_cfg(runtime, str(model_path or ""))
        )
    if normalized_family == "yolox":
        return bool(_resolve_yolox_demo_entry(runtime)) and bool(
            _resolve_yolox_variant(str(model_path or ""))
        )
    if normalized_family == "yolo_nas":
        return bool(_resolve_yolo_nas_variant(str(model_path or "")))
    if normalized_family in {"yolov3", "yolov4"}:
        return bool(_resolve_darknet_cfg(runtime, normalized_family, str(model_path or "")))
    if normalized_family == "ppyoloe":
        return bool(_resolve_ppyoloe_infer_entry(runtime)) and bool(
            _resolve_ppyoloe_cfg(runtime, str(model_path or ""))
        )
    return False


def build_ecosystem_predict_reason(
    runtime: EcosystemRuntimeInfo,
    *,
    task_type: str | None = "detect",
    model_path: str | Path | None = None,
) -> str:
    normalized_task = str(task_type or "detect").strip().lower()
    if not runtime.available:
        return runtime.describe()
    if normalized_task != "detect":
        return f"{runtime.display_name} 当前仅接入了 detect 统一推理桥，暂不支持 {normalized_task} 任务。"

    family = str(runtime.family or "").strip().lower()
    if family == "yolor":
        if not _resolve_yolor_detect_entry(runtime):
            return f"{runtime.display_name} 缺少 detect.py，当前还不能进入统一推理桥。"
        if not _resolve_yolor_cfg(runtime, str(model_path or "")):
            return f"{runtime.display_name} 缺少与当前权重匹配的 cfg 文件，当前还不能进入统一推理桥。"
        return ""
    if family == "yolox":
        if not _resolve_yolox_demo_entry(runtime):
            return f"{runtime.display_name} 缺少 tools/demo.py，当前还不能进入统一推理桥。"
        if not _resolve_yolox_variant(str(model_path or "")):
            return f"{runtime.display_name} 当前仅接入 yolox_nano/tiny/s/m/l/x detect 推理桥。"
        return ""
    if family == "yolo_nas":
        if not _resolve_yolo_nas_variant(str(model_path or "")):
            return "YOLO-NAS 当前仅接入 yolo_nas_s/m/l detect 推理桥。"
        return ""
    if family in {"yolov3", "yolov4"}:
        if not _resolve_darknet_cfg(runtime, family, str(model_path or "")):
            return f"{runtime.display_name} 缺少与当前权重匹配的 Darknet cfg 文件，当前还不能进入统一推理桥。"
        return ""
    if family == "ppyoloe":
        if not _resolve_ppyoloe_infer_entry(runtime):
            return f"{runtime.display_name} 缺少 tools/infer.py，当前还不能进入统一推理桥。"
        if not _resolve_ppyoloe_cfg(runtime, str(model_path or "")):
            return f"{runtime.display_name} 缺少与当前权重匹配的 PP-YOLOE 配置文件，当前还不能进入统一推理桥。"
        return ""
    return f"{runtime.display_name} 当前尚未接入统一推理桥。"


def ecosystem_track_bridge_ready(
    family: str | None,
    *,
    task_type: str | None = "detect",
    runtime: EcosystemRuntimeInfo | None = None,
    model_path: str | Path | None = None,
) -> bool:
    return ecosystem_predict_bridge_ready(
        family,
        task_type=task_type,
        runtime=runtime,
        model_path=model_path,
    )


def run_ecosystem_prediction(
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
) -> EcosystemPredictResult:
    return execute_ecosystem_prediction(
        runtime,
        weights=weights,
        source=source,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        save=save,
        run_name=run_name,
        project_dir=project_dir,
        on_line=on_line,
        stop_check=stop_check,
        predict_ready=ecosystem_predict_bridge_ready,
        predict_reason=build_ecosystem_predict_reason,
        collect_images=_collect_prediction_images,
        predict_project_dir_factory=_ecosystem_predict_project_dir,
        run_name_factory=_ecosystem_run_name,
        yolor_writer=_write_yolor_predict_runner,
        yolox_writer=_write_yolox_predict_runner,
        yolo_nas_writer=_write_yolo_nas_predict_runner,
        darknet_writer=_write_darknet_predict_runner,
        ppyoloe_writer=_write_ppyoloe_predict_runner,
        stream_runner=_run_streaming_subprocess,
        env_overrides_builder=_ecosystem_env_overrides,
        payload_converter=_prediction_payload_to_results,
    )


__all__ = [
    "build_ecosystem_predict_reason",
    "ecosystem_predict_bridge_ready",
    "ecosystem_track_bridge_ready",
    "run_ecosystem_prediction",
]
