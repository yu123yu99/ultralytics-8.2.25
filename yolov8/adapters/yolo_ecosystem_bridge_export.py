#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export helpers for external YOLO ecosystem bridges."""
from __future__ import annotations

from pathlib import Path
import json
import zipfile
from typing import Any

from yolov8.utils.yolo_ecosystem_runtime import EcosystemRuntimeInfo
from yolov8.adapters.yolo_ecosystem_bridge_results import EcosystemExportResult
from yolov8.adapters.yolo_ecosystem_bridge_common import (
    _YOLOX_VARIANT_SPECS,
    _normalize_device,
    _python_dll_search_dirs,
    _resolve_darknet_cfg,
    _resolve_paddle_visible_devices,
    _resolve_ppyoloe_cfg,
    _resolve_ppyoloe_export_python,
    _resolve_runtime_relative,
    _resolve_yolox_variant,
)


def _resolve_darknet_names(runtime: EcosystemRuntimeInfo) -> str:
    for relative in ("data/coco.names", "data/obj.names"):
        resolved = _resolve_runtime_relative(runtime, relative)
        if resolved:
            return resolved
    return ""


def _resolve_ppyoloe_infer_entry(runtime: EcosystemRuntimeInfo) -> str:
    return _resolve_runtime_relative(runtime, "tools/infer.py")


def _resolve_ppyoloe_export_entry(runtime: EcosystemRuntimeInfo) -> str:
    return _resolve_runtime_relative(runtime, "tools/export_model.py")


def _write_ppyoloe_export_config_file(
    runtime: EcosystemRuntimeInfo,
    *,
    weights: str,
    imgsz: int,
    device: str,
    project_dir: str,
    run_name: str,
    cfg: str = "",
) -> str:
    resolved_cfg = _resolve_ppyoloe_cfg(runtime, weights, explicit_cfg=cfg)
    if not resolved_cfg:
        raise RuntimeError("PP-YOLOE 缺少可用的导出配置文件")

    save_dir = Path(project_dir) / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    config_file = save_dir / "ppyoloe_export_runtime.yml"
    use_gpu = _resolve_paddle_visible_devices(device)[1]
    config_file.write_text(
        "\n".join(
            [
                "_BASE_:",
                f"  - {Path(resolved_cfg).resolve().as_posix()}",
                "",
                f"weights: {Path(str(weights)).resolve().as_posix()}",
                f"pretrain_weights: {Path(str(weights)).resolve().as_posix()}",
                f"use_gpu: {'true' if use_gpu else 'false'}",
                "",
                "export:",
                "  post_process: false",
                "  nms: false",
                "  benchmark: false",
                "",
                "TestReader:",
                "  inputs_def:",
                f"    image_shape: [1, 3, {int(imgsz)}, {int(imgsz)}]",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return str(config_file)

def _ensure_export_source_exists(path_value: str | Path, *, label: str) -> Path:
    candidate = Path(str(path_value)).expanduser()
    if not candidate.is_absolute():
        candidate = candidate.resolve()
    if not candidate.exists():
        raise RuntimeError(f"{label}不存在：{candidate}")
    return candidate

def _create_native_export_bundle(
    *,
    family: str,
    weights: str,
    export_format: str,
    project_dir: str,
    run_name: str,
    entries: list[tuple[str, Path]],
    manifest: dict[str, Any],
) -> EcosystemExportResult:
    save_dir = Path(project_dir) / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = save_dir / f"{Path(str(weights)).stem}_{export_format}.zip"
    manifest_payload = dict(manifest)
    artifact_items = []
    for archive_name, source_path in entries:
        top_level = archive_name.split("/", 1)[0]
        artifact_items.append(
            {
                "archive_path": archive_name,
                "source_name": source_path.name,
                "category": top_level,
            }
        )
    manifest_payload.setdefault("family", family)
    manifest_payload.setdefault("bundle_type", "native_bundle")
    manifest_payload.setdefault("export_format", export_format)
    manifest_payload.setdefault("output_kind", "archive")
    manifest_payload.setdefault("weights_name", Path(str(weights)).name)
    manifest_payload.setdefault("task_type", "detect")
    manifest_payload["files"] = [archive_name for archive_name, _source in entries]
    manifest_payload["artifacts"] = artifact_items

    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for archive_name, source_path in entries:
            bundle.write(source_path, archive_name)
        bundle.writestr(
            "bundle_manifest.json",
            json.dumps(manifest_payload, ensure_ascii=False, indent=2),
        )

    return EcosystemExportResult(
        output_path=str(bundle_path),
        stdout=f"{family} native bundle export ok",
        command=["internal-native-bundle", family, export_format, str(bundle_path)],
    )

def _write_ppyoloe_export_runner(
    *,
    runtime: EcosystemRuntimeInfo,
    weights: str,
    imgsz: int,
    device: str,
    project_dir: str,
    run_name: str,
    export_format: str,
) -> tuple[list[str], str]:
    fmt = str(export_format or "onnx").strip().lower()
    if fmt != "onnx":
        raise RuntimeError(f"PP-YOLOE unsupported export format: {fmt}")

    runtime_config = _write_ppyoloe_export_config_file(
        runtime,
        weights=weights,
        imgsz=imgsz,
        device=device,
        project_dir=project_dir,
        run_name=run_name,
        cfg="",
    )
    save_dir = Path(project_dir) / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    output_path = save_dir / f"{Path(str(weights)).stem}.onnx"
    script_path = save_dir / f"{Path(str(weights)).stem}_ppyoloe_export.py"
    payload_literal = repr(
        {
            "source_root": str(Path(str(runtime.root_dir)).resolve()),
            "config": runtime_config,
            "weights": str(Path(str(weights)).resolve()),
            "device": "gpu" if _normalize_device(device) != "cpu" else "cpu",
            "output_path": str(output_path.resolve()),
            "reference_path": str(output_path.with_suffix(".paddle_reference.npz").resolve()),
            "image_size": int(imgsz),
            "opset": 11,
            "dll_dirs": [str(path) for path in _python_dll_search_dirs(_resolve_ppyoloe_export_python(runtime))],
        }
    )
    script_lines = [
        "import copy",
        "import os",
        "import sys",
        "from pathlib import Path",
        "",
        f"PAYLOAD = {payload_literal}",
        "for dll_dir in PAYLOAD.get('dll_dirs', []):",
        "    if not dll_dir:",
        "        continue",
        "    os.environ['PATH'] = dll_dir + os.pathsep + os.environ.get('PATH', '')",
        "    if hasattr(os, 'add_dll_directory'):",
        "        try:",
        "            os.add_dll_directory(dll_dir)",
        "        except OSError:",
        "            pass",
        "os.environ.setdefault('FLAGS_enable_pir_api', '0')",
        "os.environ.setdefault('FLAGS_enable_pir_in_executor', '0')",
        "sys.path.insert(0, PAYLOAD['source_root'])",
        "",
        "import paddle",
        "import numpy as np",
        "from paddle.base.framework import Variable",
        "from paddle.base.layer_helper import LayerHelper",
        "from ppdet.core.workspace import load_config, merge_config",
        "from ppdet.engine import Trainer",
        "from ppdet.engine.trainer import convert_bn",
        "from ppdet.modeling.heads.ppyoloe_head import ESEAttn",
        "import paddle2onnx",
        "",
        "_ORIGINAL_SIGMOID = paddle.nn.functional.sigmoid",
        "",
        "@paddle.jit.not_to_static",
        "def _legacy_safe_sigmoid(value):",
        "    if isinstance(value, Variable):",
        "        helper = LayerHelper('sigmoid', **locals())",
        "        output = helper.create_variable_for_type_inference(dtype=value.dtype)",
        "        helper.append_op(type='sigmoid', inputs={'X': value}, outputs={'Out': output})",
        "        return output",
        "    return _ORIGINAL_SIGMOID(value)",
        "",
        "def _paddle3_compatible_ese_forward(self, feat, avg_feat):",
        "    weight = _legacy_safe_sigmoid(self.fc(avg_feat))",
        "    return self.conv(feat * weight) if self.conv else feat * weight",
        "",
        "ESEAttn.forward = _paddle3_compatible_ese_forward",
        "paddle.nn.functional.sigmoid = _legacy_safe_sigmoid",
        "",
        "class _OnnxExportWrapper(paddle.nn.Layer):",
        "    def __init__(self, model):",
        "        super().__init__()",
        "        self.model = model",
        "",
        "    def forward(self, image, scale_factor):",
        "        outputs = self.model({",
        "            'image': image,",
        "            'scale_factor': scale_factor,",
        "        })",
        "        return outputs['bbox'], outputs['bbox_num']",
        "",
        "def main():",
        "    use_gpu = PAYLOAD['device'] == 'gpu' and paddle.is_compiled_with_cuda()",
        "    paddle.set_device('gpu' if use_gpu else 'cpu')",
        "    cfg = load_config(PAYLOAD['config'])",
        "    merge_config({'weights': PAYLOAD['weights'], 'use_gpu': use_gpu})",
        "    if 'use_gpu' not in cfg:",
        "        cfg.use_gpu = use_gpu",
        "    trainer = Trainer(cfg, mode='test')",
        "    trainer.load_weights(cfg.weights)",
        "    for attr in ('aux_neck', 'aux_head', 'inputs'):",
        "        if hasattr(trainer.model, attr):",
        "            trainer.model.__delattr__(attr)",
        "    trainer.model.eval()",
        "    model = copy.deepcopy(trainer.model)",
        "    convert_bn(model)",
        "    for layer in model.sublayers(include_self=True):",
        "        layer.export_mode = True",
        "    model.eval()",
        "    export_model = _OnnxExportWrapper(model)",
        "    export_model.eval()",
        "    image_size = int(PAYLOAD['image_size'])",
        "    input_spec = [",
        "        paddle.static.InputSpec([1, 3, image_size, image_size], 'float32', 'image'),",
        "        paddle.static.InputSpec([1, 2], 'float32', 'scale_factor'),",
        "    ]",
        "    with paddle.no_grad():",
        "        reference_outputs = export_model(",
        "            paddle.zeros([1, 3, image_size, image_size], dtype='float32'),",
        "            paddle.ones([1, 2], dtype='float32'),",
        "        )",
        "    if not isinstance(reference_outputs, (tuple, list)):",
        "        reference_outputs = (reference_outputs,)",
        "    np.savez(",
        "        PAYLOAD['reference_path'],",
        "        **{f'output_{index}': value.numpy() for index, value in enumerate(reference_outputs)},",
        "    )",
        "    output_prefix = str(Path(PAYLOAD['output_path']).with_suffix(''))",
        "    paddle.onnx.export(export_model, output_prefix, input_spec=input_spec, opset_version=int(PAYLOAD['opset']))",
        "    generated = Path(output_prefix + '.onnx')",
        "    output_path = Path(PAYLOAD['output_path'])",
        "    if not generated.exists() and output_path.exists():",
        "        generated = output_path",
        "    if not generated.exists():",
        "        raise RuntimeError(f'PP-YOLOE ONNX 导出未生成目标文件: {output_path}')",
        "    if generated.resolve() != output_path.resolve():",
        "        generated.replace(output_path)",
        "",
        "if __name__ == '__main__':",
        "    main()",
    ]
    script_path.write_text("\n".join(script_lines) + "\n", encoding="utf-8")
    return [_resolve_ppyoloe_export_python(runtime), str(script_path)], str(output_path)

def _write_yolox_export_exp_file(
    *,
    weights: str,
    imgsz: int,
    project_dir: str,
    run_name: str,
) -> str:
    variant = _resolve_yolox_variant(weights)
    if not variant:
        raise RuntimeError("当前 YOLOX 权重名称无法映射到已支持的 yolox_nano/tiny/s/m/l/x 变体。")
    spec = _YOLOX_VARIANT_SPECS[variant]
    exp_file = Path(project_dir) / run_name / f"{variant}_export_exp.py"
    exp_file.parent.mkdir(parents=True, exist_ok=True)
    exp_file.write_text(
        "\n".join(
            [
                "from yolox.exp import Exp as MyExp",
                "",
                "class Exp(MyExp):",
                "    def __init__(self):",
                "        super().__init__()",
                f"        self.depth = {spec['depth']}",
                f"        self.width = {spec['width']}",
                f"        self.test_size = ({int(imgsz)}, {int(imgsz)})",
                f"        self.input_size = ({int(imgsz)}, {int(imgsz)})",
                f"        self.exp_name = {run_name!r}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return str(exp_file)

def _build_darknet_native_export_bundle(
    runtime: EcosystemRuntimeInfo,
    *,
    weights: str,
    family: str,
    project_dir: str,
    run_name: str,
) -> EcosystemExportResult:
    weights_path = _ensure_export_source_exists(weights, label=f"{runtime.display_name}权重文件")
    cfg_path = _resolve_darknet_cfg(runtime, family, str(weights))
    if not cfg_path:
        raise RuntimeError("Darknet 缺少可用的原生导出 cfg 文件")

    entries: list[tuple[str, Path]] = [
        ("weights/" + weights_path.name, weights_path),
        ("cfg/" + Path(cfg_path).name, _ensure_export_source_exists(cfg_path, label="Darknet cfg")),
    ]
    names_path = _resolve_darknet_names(runtime)
    if names_path:
        entries.append(("data/" + Path(names_path).name, _ensure_export_source_exists(names_path, label="Darknet names")))
    for entry_value in (runtime.train_entry, runtime.val_entry):
        if not entry_value:
            continue
        entry_path = Path(str(entry_value))
        if entry_path.exists():
            archive_name = "runtime/" + entry_path.name
            if archive_name not in [name for name, _source in entries]:
                entries.append((archive_name, entry_path.resolve()))

    manifest = {
        "display_name": runtime.display_name,
        "runtime_root": str(runtime.root_dir),
        "task_type": "detect",
        "launch_hint": "使用 runtime/darknet*.exe 搭配 cfg 与 weights 运行原生 Darknet 推理。",
    }
    return _create_native_export_bundle(
        family=family,
        weights=weights,
        export_format="native_bundle",
        project_dir=project_dir,
        run_name=run_name,
        entries=entries,
        manifest=manifest,
    )

def _build_ppyoloe_native_export_bundle(
    runtime: EcosystemRuntimeInfo,
    *,
    weights: str,
    project_dir: str,
    run_name: str,
) -> EcosystemExportResult:
    weights_path = _ensure_export_source_exists(weights, label="PP-YOLOE权重文件")
    cfg_path = _resolve_ppyoloe_cfg(runtime, str(weights))
    if not cfg_path:
        raise RuntimeError("PP-YOLOE 缺少可用的原生导出配置文件")

    entries: list[tuple[str, Path]] = [
        ("weights/" + weights_path.name, weights_path),
        ("configs/" + Path(cfg_path).name, _ensure_export_source_exists(cfg_path, label="PP-YOLOE配置文件")),
    ]
    for entry_value, label in (
        (_resolve_ppyoloe_infer_entry(runtime), "PP-YOLOE infer 脚本"),
        (_resolve_ppyoloe_export_entry(runtime), "PP-YOLOE export 脚本"),
    ):
        if entry_value:
            entry_path = _ensure_export_source_exists(entry_value, label=label)
            archive_name = "runtime/tools/" + entry_path.name
            if archive_name not in [name for name, _source in entries]:
                entries.append((archive_name, entry_path))

    manifest = {
        "display_name": runtime.display_name,
        "runtime_root": str(runtime.root_dir),
        "task_type": "detect",
        "export_python": _resolve_ppyoloe_export_python(runtime),
        "launch_hint": "使用 bundle 中的配置与权重执行原生 PaddleDetection 推理，或在兼容环境中继续转换。",
    }
    return _create_native_export_bundle(
        family="ppyoloe",
        weights=weights,
        export_format="native_bundle",
        project_dir=project_dir,
        run_name=run_name,
        entries=entries,
        manifest=manifest,
    )
