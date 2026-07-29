#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Execution orchestration for external YOLO ecosystem export bridges."""
from __future__ import annotations

from pathlib import Path
import shutil
import sys
from typing import Callable

from yolov8.utils.yolo_ecosystem_runtime import EcosystemRuntimeInfo
from yolov8.utils.yolo_ecosystem_runtime_python import runtime_python_executable
from yolov8.adapters.yolo_ecosystem_bridge_results import EcosystemExportResult


def execute_ecosystem_export(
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
    export_ready: Callable[..., bool],
    export_reason: Callable[..., str],
    run_name_factory: Callable[[str, str], str],
    stream_runner: Callable[..., str],
    env_overrides_builder: Callable[..., dict[str, str]],
    darknet_native_bundle_builder: Callable[..., EcosystemExportResult],
    ppyoloe_native_bundle_builder: Callable[..., EcosystemExportResult],
    ppyoloe_export_runner: Callable[..., tuple[list[str], str]],
    yolox_export_exp_writer: Callable[..., str],
    runtime_relative_resolver: Callable[[EcosystemRuntimeInfo, str], str],
    yolo_nas_source_root_resolver: Callable[[EcosystemRuntimeInfo], str],
    yolo_nas_variant_resolver: Callable[[str], str],
    yolo_nas_pretrained_check: Callable[[str, str], bool],
) -> EcosystemExportResult:
    del half
    family = str(runtime.family or "").strip().lower()
    fmt = str(export_format or "onnx").strip().lower()
    if not export_ready(
        family,
        task_type="detect",
        runtime=runtime,
        model_path=weights,
        export_format=fmt,
    ):
        raise RuntimeError(export_reason(runtime, model_path=weights, export_format=fmt))

    project = project_dir or str(Path("runs") / "export")
    name = run_name or run_name_factory(weights, f"ecosystem_export_{fmt}")
    save_dir = Path(project) / name
    save_dir.mkdir(parents=True, exist_ok=True)

    if family in {"yolov3", "yolov4"} and fmt == "native_bundle":
        return darknet_native_bundle_builder(
            runtime,
            weights=weights,
            family=family,
            project_dir=project,
            run_name=name,
        )

    if family == "yolor":
        entry = runtime_relative_resolver(runtime, "models/export.py")
        command = [
            sys.executable,
            entry,
            "--weights",
            str(Path(str(weights)).resolve()),
            "--img-size",
            str(int(imgsz)),
            str(int(imgsz)),
            "--batch-size",
            "1",
        ]
        stdout = stream_runner(
            command,
            cwd=runtime.root_dir,
            on_line=on_line,
            stop_check=stop_check,
            env_overrides=env_overrides_builder(family, device, runtime),
        )
        suffix_map = {"onnx": ".onnx", "torchscript": ".torchscript.pt", "coreml": ".mlmodel"}
        generated = Path(str(weights)).resolve().with_suffix(suffix_map[fmt])
        output_path = save_dir / generated.name
        if generated.exists():
            shutil.copy2(generated, output_path)
        return EcosystemExportResult(output_path=str(output_path), stdout=stdout, command=command)

    if family == "yolox":
        exp_file = yolox_export_exp_writer(weights=weights, imgsz=imgsz, project_dir=project, run_name=name)
        entry = runtime_relative_resolver(runtime, "tools/export_onnx.py" if fmt == "onnx" else "tools/export_torchscript.py")
        suffix = ".onnx" if fmt == "onnx" else ".torchscript.pt"
        output_path = save_dir / f"{Path(str(weights)).stem}{suffix}"
        command = [
            sys.executable,
            entry,
            "-f",
            exp_file,
            "-c",
            str(Path(str(weights)).resolve()),
            "--output-name",
            str(output_path),
        ]
        stdout = stream_runner(
            command,
            cwd=runtime.root_dir,
            on_line=on_line,
            stop_check=stop_check,
            env_overrides=env_overrides_builder(family, device, runtime),
        )
        return EcosystemExportResult(output_path=str(output_path), stdout=stdout, command=command)

    if family == "yolo_nas":
        output_path = save_dir / f"{Path(str(weights)).stem}{'.onnx' if fmt == 'onnx' else '.torchscript.pt'}"
        script_path = save_dir / f"{Path(str(weights)).stem}_{fmt}_export.py"
        variant = yolo_nas_variant_resolver(str(weights))
        payload_literal = repr(
            {
                "source_root": yolo_nas_source_root_resolver(runtime),
                "weights": str(Path(str(weights)).resolve()),
                "variant": variant,
                "output_path": str(output_path.resolve()),
                "imgsz": int(imgsz),
                "format": fmt,
                "use_pretrained_coco": yolo_nas_pretrained_check(weights, variant or ""),
            }
        )
        script_lines = [
            "import sys",
            "from pathlib import Path",
            "import torch",
            f"PAYLOAD = {payload_literal}",
            "sys.path.insert(0, PAYLOAD['source_root'])",
            "from super_gradients.training import models",
            "",
            "def _build_model():",
            "    kwargs = {'model_name': PAYLOAD['variant']}",
            "    if PAYLOAD['use_pretrained_coco']:",
            "        kwargs['pretrained_weights'] = 'coco'",
            "    else:",
            "        kwargs['checkpoint_path'] = PAYLOAD['weights']",
            "    return models.get(**kwargs)",
            "",
            "def main():",
            "    model = _build_model()",
            "    model.eval()",
            "    dummy = torch.randn(1, 3, PAYLOAD['imgsz'], PAYLOAD['imgsz'])",
            "    if PAYLOAD['format'] == 'torchscript':",
            "        scripted = torch.jit.trace(model, dummy)",
            "        scripted.save(PAYLOAD['output_path'])",
            "    else:",
            "        torch.onnx.export(model, dummy, PAYLOAD['output_path'], opset_version=12, input_names=['images'], output_names=['output'])",
            "",
            "if __name__ == '__main__':",
            "    main()",
        ]
        script_path.write_text("\n".join(script_lines) + "\n", encoding="utf-8")
        command = [runtime_python_executable(runtime), str(script_path)]
        stdout = stream_runner(
            command,
            cwd=runtime.root_dir,
            on_line=on_line,
            stop_check=stop_check,
            env_overrides=env_overrides_builder(family, device, runtime),
        )
        return EcosystemExportResult(output_path=str(output_path), stdout=stdout, command=command)

    if family == "ppyoloe":
        if fmt == "native_bundle":
            return ppyoloe_native_bundle_builder(
                runtime,
                weights=weights,
                project_dir=project,
                run_name=name,
            )
        command, output_path_str = ppyoloe_export_runner(
            runtime=runtime,
            weights=weights,
            imgsz=imgsz,
            device=device,
            project_dir=project,
            run_name=name,
            export_format=fmt,
        )
        stdout = stream_runner(
            command,
            cwd=runtime.root_dir,
            on_line=on_line,
            stop_check=stop_check,
            env_overrides=env_overrides_builder(family, device, runtime),
        )
        output_path = Path(output_path_str)
        if not output_path.exists():
            raise RuntimeError(f"PP-YOLOE 统一导出桥未生成目标文件：{output_path}")
        return EcosystemExportResult(output_path=str(output_path), stdout=stdout, command=command)

    raise RuntimeError(export_reason(runtime, model_path=weights, export_format=fmt))


__all__ = ["execute_ecosystem_export"]
