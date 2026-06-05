"""Export facade functions for external YOLO runtimes."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Callable

from yolov8.utils.yolo_ecosystem_runtime import EcosystemRuntimeInfo
from yolov8.adapters.yolo_ecosystem_bridge_export_execution import execute_ecosystem_export
from yolov8.adapters.yolo_ecosystem_bridge_results import EcosystemExportResult
from yolov8.adapters.yolo_ecosystem_bridge_export import (
    _build_darknet_native_export_bundle,
    _build_ppyoloe_native_export_bundle,
    _write_ppyoloe_export_runner,
    _write_yolox_export_exp_file,
)
from yolov8.adapters.yolo_ecosystem_bridge_common import (
    _ecosystem_env_overrides,
    _ecosystem_run_name,
    _probe_paddle2onnx_runtime as _default_probe_paddle2onnx_runtime,
    _resolve_darknet_cfg,
    _resolve_paddle_visible_devices,
    _resolve_ppyoloe_cfg,
    _resolve_ppyoloe_export_python,
    _resolve_runtime_relative,
    _resolve_yolor_cfg,
    _resolve_yolo_nas_variant,
    _resolve_yolox_variant,
    _run_streaming_subprocess as _default_run_streaming_subprocess,
    _yolo_nas_uses_pretrained_coco,
)
from yolov8.adapters.yolo_ecosystem_bridge_predict import (
    _resolve_ppyoloe_export_entry,
    _resolve_yolo_nas_source_root,
)


def _bridge_attr(name: str, default):
    bridge = sys.modules.get("yolov8.adapters.yolo_ecosystem_bridge")
    return getattr(bridge, name, default) if bridge is not None else default


def _probe_paddle2onnx_runtime(*args, **kwargs):
    current = _bridge_attr("_probe_paddle2onnx_runtime", _default_probe_paddle2onnx_runtime)
    if current is not _probe_paddle2onnx_runtime:
        return current(*args, **kwargs)
    return _default_probe_paddle2onnx_runtime(*args, **kwargs)


def _run_streaming_subprocess(*args, **kwargs):
    current = _bridge_attr("_run_streaming_subprocess", _default_run_streaming_subprocess)
    if current is not _run_streaming_subprocess:
        return current(*args, **kwargs)
    return _default_run_streaming_subprocess(*args, **kwargs)


_ECOSYSTEM_EXPORT_FORMATS = {
    "yolov3": {"native_bundle"},
    "yolov4": {"native_bundle"},
    "yolor": {"onnx", "torchscript", "coreml"},
    "yolox": {"onnx", "torchscript"},
    "yolo_nas": {"onnx", "torchscript"},
    "ppyoloe": {"native_bundle", "onnx"},
}

_ECOSYSTEM_EXPORT_PREFERENCE = ("onnx", "torchscript", "coreml", "native_bundle")


def _supported_ecosystem_export_formats(family: str | None) -> tuple[str, ...]:
    normalized_family = str(family or "").strip().lower()
    formats = _ECOSYSTEM_EXPORT_FORMATS.get(normalized_family, set())
    return tuple(sorted(formats))


def _supported_ecosystem_export_formats(family: str | None) -> tuple[str, ...]:
    normalized_family = str(family or "").strip().lower()
    formats = _ECOSYSTEM_EXPORT_FORMATS.get(normalized_family, set())
    return tuple(sorted(formats))


def preferred_ecosystem_export_format(
    family: str | None,
    *,
    task_type: str | None = "detect",
    runtime: EcosystemRuntimeInfo | None = None,
    model_path: str | Path | None = None,
) -> str | None:
    normalized_family = str(family or "").strip().lower()
    supported = _supported_ecosystem_export_formats(normalized_family)
    if not supported:
        return None
    preferred_seed = _ECOSYSTEM_EXPORT_PREFERENCE
    if normalized_family == "ppyoloe" and sys.platform.startswith("win"):
        preferred_seed = ("native_bundle", "onnx", "torchscript", "coreml")
    preferred_order = [fmt for fmt in preferred_seed if fmt in supported]
    preferred_order.extend(fmt for fmt in supported if fmt not in preferred_order)
    export_ready = _bridge_attr("ecosystem_export_bridge_ready", ecosystem_export_bridge_ready)
    for export_format in preferred_order:
        if export_ready(
            normalized_family,
            task_type=task_type,
            runtime=runtime,
            model_path=model_path,
            export_format=export_format,
        ):
            return export_format
    return None


def ecosystem_export_bridge_ready(
    family: str | None,
    *,
    task_type: str | None = "detect",
    runtime: EcosystemRuntimeInfo | None = None,
    model_path: str | Path | None = None,
    export_format: str | None = None,
) -> bool:
    normalized_family = str(family or "").strip().lower()
    normalized_task = str(task_type or "detect").strip().lower()
    normalized_format = str(export_format or "onnx").strip().lower()
    if normalized_task != "detect":
        return False
    if normalized_family not in _ECOSYSTEM_EXPORT_FORMATS:
        return False
    if normalized_format not in _ECOSYSTEM_EXPORT_FORMATS[normalized_family]:
        return False
    if runtime is None:
        return True
    if normalized_family in {"yolov3", "yolov4"} and normalized_format == "native_bundle":
        return bool(getattr(runtime, "root_dir", "")) and bool(
            _resolve_darknet_cfg(runtime, normalized_family, str(model_path or ""))
        )
    if normalized_family == "ppyoloe" and normalized_format == "native_bundle":
        return bool(getattr(runtime, "root_dir", "")) and bool(
            _resolve_ppyoloe_cfg(runtime, str(model_path or ""))
        )
    if not runtime.available:
        return False
    if normalized_family == "yolor":
        return bool(_resolve_runtime_relative(runtime, "models/export.py")) and bool(
            _resolve_yolor_cfg(runtime, str(model_path or ""))
        )
    if normalized_family == "yolox":
        script_name = "tools/export_onnx.py" if normalized_format == "onnx" else "tools/export_torchscript.py"
        return bool(_resolve_runtime_relative(runtime, script_name)) and bool(
            _resolve_yolox_variant(str(model_path or ""))
        )
    if normalized_family == "yolo_nas":
        return bool(_resolve_yolo_nas_variant(str(model_path or "")))
    if normalized_family == "ppyoloe":
        paddle2onnx_ready, _reason = _probe_paddle2onnx_runtime(_resolve_ppyoloe_export_python(runtime))
        return paddle2onnx_ready and bool(_resolve_ppyoloe_export_entry(runtime)) and bool(
            _resolve_ppyoloe_cfg(runtime, str(model_path or ""))
        )
    return False


def run_ecosystem_export(
    runtime: EcosystemRuntimeInfo,
    *,
    weights: str,
    export_format: str,
    imgsz: int,
    half: bool,
    device: str,
    run_name: str = "",
    project_dir: str = "",
    on_line: Callable[[str], None] | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> EcosystemExportResult:
    return execute_ecosystem_export(
        runtime,
        weights=weights,
        export_format=export_format,
        imgsz=imgsz,
        half=half,
        device=device,
        run_name=run_name,
        project_dir=project_dir,
        on_line=on_line,
        stop_check=stop_check,
        export_ready=ecosystem_export_bridge_ready,
        export_reason=build_ecosystem_export_reason,
        run_name_factory=_ecosystem_run_name,
        stream_runner=_run_streaming_subprocess,
        env_overrides_builder=_ecosystem_env_overrides,
        darknet_native_bundle_builder=_build_darknet_native_export_bundle,
        ppyoloe_native_bundle_builder=_build_ppyoloe_native_export_bundle,
        ppyoloe_export_runner=_write_ppyoloe_export_runner,
        yolox_export_exp_writer=_write_yolox_export_exp_file,
        runtime_relative_resolver=_resolve_runtime_relative,
        yolo_nas_source_root_resolver=_resolve_yolo_nas_source_root,
        yolo_nas_variant_resolver=_resolve_yolo_nas_variant,
        yolo_nas_pretrained_check=_yolo_nas_uses_pretrained_coco,
    )


def build_ecosystem_export_reason(
    runtime: EcosystemRuntimeInfo,
    *,
    task_type: str | None = "detect",
    model_path: str | Path | None = None,
    export_format: str | None = None,
) -> str:
    normalized_task = str(task_type or "detect").strip().lower()
    normalized_family = str(runtime.family or "").strip().lower()
    normalized_format = str(export_format or "onnx").strip().lower()

    if normalized_family in {"yolov3", "yolov4"} and normalized_format == "native_bundle":
        if not getattr(runtime, "root_dir", ""):
            return runtime.describe()
        if not _resolve_darknet_cfg(runtime, normalized_family, str(model_path or "")):
            return f"{runtime.display_name} 缺少与当前权重匹配的 Darknet cfg，当前还不能生成原生交付包。"
        return ""
    if normalized_family == "ppyoloe" and normalized_format == "native_bundle":
        if not getattr(runtime, "root_dir", ""):
            return runtime.describe()
        if not _resolve_ppyoloe_cfg(runtime, str(model_path or "")):
            return f"{runtime.display_name} 缺少与当前权重匹配的 PP-YOLOE 配置文件，当前还不能生成原生交付包。"
        return ""

    if not runtime.available:
        return runtime.describe()
    if normalized_family in {"yolov3", "yolov4"}:
        return f"{runtime.display_name} 当前仅支持导出 native_bundle 原生交付包；如需 ONNX/OpenVINO，请继续使用外部转换链。"
    if normalized_task != "detect":
        return f"{runtime.display_name} 当前仅接入 detect 导出桥，暂不支持 {normalized_task} 任务。"
    if normalized_family not in _ECOSYSTEM_EXPORT_FORMATS:
        return f"{runtime.display_name} 当前尚未接入统一导出桥。"
    if normalized_format not in _ECOSYSTEM_EXPORT_FORMATS[normalized_family]:
        supported = ", ".join(sorted(_ECOSYSTEM_EXPORT_FORMATS[normalized_family]))
        return f"{runtime.display_name} 当前仅支持导出 {supported}。"
    if normalized_family == "yolor" and not _resolve_runtime_relative(runtime, "models/export.py"):
        return f"{runtime.display_name} 缺少 models/export.py，当前还不能进入统一导出桥。"
    if normalized_family == "yolox":
        script_name = "tools/export_onnx.py" if normalized_format == "onnx" else "tools/export_torchscript.py"
        if not _resolve_runtime_relative(runtime, script_name):
            return f"{runtime.display_name} 缺少 {Path(script_name).name}，当前还不能进入统一导出桥。"
    if normalized_family == "yolo_nas" and not _resolve_yolo_nas_variant(str(model_path or "")):
        return f"{runtime.display_name} 缺少与当前权重匹配的 YOLO-NAS 变体信息，当前还不能进入统一导出桥。"
    if normalized_family == "ppyoloe":
        if normalized_format == "onnx":
            paddle2onnx_ready, paddle2onnx_reason = _probe_paddle2onnx_runtime(_resolve_ppyoloe_export_python(runtime))
            if not paddle2onnx_ready:
                export_python = _resolve_ppyoloe_export_python(runtime)
                prefix = f"PP-YOLOE 导出 Python：{export_python}。"
                return f"{prefix}{paddle2onnx_reason}"
            if not _resolve_ppyoloe_export_entry(runtime):
                return f"{runtime.display_name} 缺少 tools/export_model.py，当前还不能进入统一导出桥。"
            if not _resolve_ppyoloe_cfg(runtime, str(model_path or "")):
                return f"{runtime.display_name} 缺少与当前权重匹配的 PP-YOLOE 配置文件，当前还不能进入统一导出桥。"
        return ""
    return f"{runtime.display_name} 当前尚未接入统一导出桥。"


__all__ = [
    "build_ecosystem_export_reason",
    "ecosystem_export_bridge_ready",
    "preferred_ecosystem_export_format",
    "run_ecosystem_export",
]
