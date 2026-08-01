#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prediction runner helpers for external YOLO ecosystem bridges."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Callable

from yolov8.utils.yolo_ecosystem_runtime import EcosystemRuntimeInfo
from yolov8.utils.yolo_ecosystem_runtime_python import runtime_python_executable
from yolov8.adapters.yolo_ecosystem_bridge_results import _BridgePredictFrameResult
from yolov8.adapters.yolo_ecosystem_bridge_common import (
    _IMAGE_SUFFIXES,
    _darknet_entry_supports_gpu,
    _ecosystem_project_dir,
    _normalize_device,
    _resolve_darknet_cfg,
    _resolve_paddle_visible_devices,
    _resolve_ppyoloe_cfg,
    _resolve_runtime_relative,
    _resolve_yolor_cfg,
    _resolve_yolo_nas_variant,
    _resolve_yolox_variant,
    _yolo_nas_uses_pretrained_coco,
)


def _predict_reason(reason_builder: Callable[..., str] | None, runtime: EcosystemRuntimeInfo, weights: str) -> str:
    if callable(reason_builder):
        return reason_builder(runtime, model_path=weights)
    return f"{runtime.display_name} predict bridge is unavailable."


def _write_ppyoloe_predict_config_file(
    runtime: EcosystemRuntimeInfo,
    *,
    weights: str,
    device: str,
    project_dir: str,
    run_name: str,
    cfg: str = "",
    reason_builder: Callable[..., str] | None = None,
) -> str:
    resolved_cfg = _resolve_ppyoloe_cfg(runtime, weights, explicit_cfg=cfg)
    if not resolved_cfg:
        raise RuntimeError(_predict_reason(reason_builder, runtime, weights))

    save_dir = Path(project_dir) / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    config_file = save_dir / "ppyoloe_predict_runtime.yml"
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
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return str(config_file)



def _ecosystem_predict_project_dir() -> str:
    return _ecosystem_project_dir("predict")


def _collect_prediction_images(source: Any) -> list[str]:
    if isinstance(source, (list, tuple, set)):
        images: list[str] = []
        for item in source:
            images.extend(_collect_prediction_images(item))
        return images

    source_path = Path(str(source)).expanduser().resolve()
    if source_path.is_file():
        return [str(source_path)]
    if source_path.is_dir():
        images = [
            str(path.resolve())
            for path in sorted(source_path.rglob("*"))
            if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
        ]
        return images
    raise RuntimeError(f"外部生态推理当前仅支持图片文件或图片目录：{source}")


def _resolve_yolor_detect_entry(runtime: EcosystemRuntimeInfo) -> str:
    return _resolve_runtime_relative(runtime, "detect.py")


def _resolve_yolor_names(runtime: EcosystemRuntimeInfo) -> str:
    return _resolve_runtime_relative(runtime, "data/coco.names")


def _resolve_yolox_demo_entry(runtime: EcosystemRuntimeInfo) -> str:
    return _resolve_runtime_relative(runtime, "tools/demo.py")


def _resolve_yolo_nas_source_root(runtime: EcosystemRuntimeInfo) -> str:
    root = Path(str(runtime.root_dir or "")).resolve()
    source_root = root / "src"
    return str(source_root) if source_root.exists() else str(root)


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


def _write_yolor_predict_runner(
    *,
    runtime: EcosystemRuntimeInfo,
    weights: str,
    image_path: str,
    imgsz: int,
    conf: float,
    iou: float,
    device: str,
    project_dir: str,
    run_name: str,
    reason_builder: Callable[..., str] | None = None,
) -> tuple[list[str], str]:
    resolved_cfg = _resolve_yolor_cfg(runtime, weights)
    resolved_names = _resolve_yolor_names(runtime)
    if not resolved_cfg or not resolved_names:
        raise RuntimeError(_predict_reason(reason_builder, runtime, weights))

    save_dir = Path(project_dir) / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    output_json = save_dir / f"{Path(image_path).stem}.predictions.json"
    script_path = save_dir / f"{Path(image_path).stem}_yolor_predict.py"
    payload_literal = repr(
        {
            "runtime_root": str(Path(str(runtime.root_dir)).resolve()),
            "weights": str(Path(str(weights)).resolve()),
            "image_path": str(Path(str(image_path)).resolve()),
            "cfg": str(Path(resolved_cfg).resolve()),
            "names_path": str(Path(resolved_names).resolve()),
            "imgsz": int(imgsz),
            "conf": float(conf),
            "iou": float(iou),
            "device": _normalize_device(device),
            "output_json": str(output_json.resolve()),
        }
    )
    script_lines = [
        "import json",
        "import os",
        "import sys",
        "from pathlib import Path",
        "",
        "import cv2",
        "import torch",
        "",
        f"PAYLOAD = {payload_literal}",
        "sys.path.insert(0, PAYLOAD['runtime_root'])",
        "",
        "from models.models import Darknet",
        "from utils.datasets import LoadImages",
        "from utils.general import non_max_suppression, scale_coords",
        "from utils.torch_utils import select_device",
        "",
        "def _load_names(path: str):",
        "    names_path = Path(path)",
        "    if not names_path.exists():",
        "        return []",
        "    return [line.strip() for line in names_path.read_text(encoding='utf-8').splitlines() if line.strip()]",
        "",
        "def main():",
        "    device = select_device(PAYLOAD['device'])",
        "    half = getattr(device, 'type', 'cpu') != 'cpu'",
        "    model = Darknet(PAYLOAD['cfg'], PAYLOAD['imgsz']).to(device)",
        "    checkpoint = torch.load(PAYLOAD['weights'], map_location=device)",
        "    state_dict = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint",
        "    model.load_state_dict(state_dict)",
        "    model.eval()",
        "    if half:",
        "        model.half()",
        "    names = _load_names(PAYLOAD['names_path'])",
        "    dataset = LoadImages(PAYLOAD['image_path'], img_size=PAYLOAD['imgsz'], auto_size=64)",
        "    predictions = []",
        "    for path, img, im0s, _ in dataset:",
        "        img_tensor = torch.from_numpy(img).to(device)",
        "        img_tensor = img_tensor.half() if half else img_tensor.float()",
        "        img_tensor /= 255.0",
        "        if img_tensor.ndimension() == 3:",
        "            img_tensor = img_tensor.unsqueeze(0)",
        "        pred = model(img_tensor, augment=False)[0]",
        "        pred = non_max_suppression(pred, PAYLOAD['conf'], PAYLOAD['iou'])",
        "        detections = []",
        "        width = int(im0s.shape[1])",
        "        height = int(im0s.shape[0])",
        "        det = pred[0] if pred else None",
        "        if det is not None and len(det):",
        "            det[:, :4] = scale_coords(img_tensor.shape[2:], det[:, :4], im0s.shape).round()",
        "            for *xyxy, score, cls_id in det.tolist():",
        "                class_id = int(cls_id)",
        "                class_name = names[class_id] if 0 <= class_id < len(names) else f'class_{class_id}'",
        "                detections.append({'class_id': class_id, 'class_name': class_name, 'confidence': float(score), 'bbox': [float(value) for value in xyxy]})",
        "        predictions.append({'image_path': str(Path(path).resolve()), 'width': width, 'height': height, 'names': {index: name for index, name in enumerate(names)}, 'detections': detections})",
        "    Path(PAYLOAD['output_json']).write_text(json.dumps({'predictions': predictions}, ensure_ascii=False, indent=2), encoding='utf-8')",
        "",
        "if __name__ == '__main__':",
        "    main()",
    ]
    script_path.write_text("\n".join(script_lines) + "\n", encoding="utf-8")
    return [sys.executable, str(script_path)], str(output_json)


def _write_yolox_predict_runner(
    *,
    runtime: EcosystemRuntimeInfo,
    weights: str,
    image_path: str,
    imgsz: int,
    conf: float,
    iou: float,
    device: str,
    project_dir: str,
    run_name: str,
    reason_builder: Callable[..., str] | None = None,
) -> tuple[list[str], str]:
    variant = _resolve_yolox_variant(weights)
    if not variant:
        raise RuntimeError(_predict_reason(reason_builder, runtime, weights))
    demo_entry = _resolve_yolox_demo_entry(runtime)
    if not demo_entry:
        raise RuntimeError(_predict_reason(reason_builder, runtime, weights))

    save_dir = Path(project_dir) / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    output_json = save_dir / f"{Path(image_path).stem}.predictions.json"
    script_path = save_dir / f"{Path(image_path).stem}_yolox_predict.py"
    payload_literal = repr(
        {
            "runtime_root": str(Path(str(runtime.root_dir)).resolve()),
            "weights": str(Path(str(weights)).resolve()),
            "image_path": str(Path(str(image_path)).resolve()),
            "variant": variant,
            "imgsz": int(imgsz),
            "conf": float(conf),
            "iou": float(iou),
            "device": "gpu" if _normalize_device(device) != "cpu" else "cpu",
            "output_json": str(output_json.resolve()),
        }
    )
    script_lines = [
        "import json",
        "import sys",
        "from pathlib import Path",
        "",
        "import torch",
        "",
        f"PAYLOAD = {payload_literal}",
        "sys.path.insert(0, PAYLOAD['runtime_root'])",
        "",
        "from tools.demo import Predictor",
        "from yolox.exp import get_exp",
        "",
        "def main():",
        "    exp = get_exp(None, PAYLOAD['variant'])",
        "    exp.test_conf = PAYLOAD['conf']",
        "    exp.nmsthre = PAYLOAD['iou']",
        "    exp.test_size = (int(PAYLOAD['imgsz']), int(PAYLOAD['imgsz']))",
        "    model = exp.get_model()",
        "    checkpoint = torch.load(PAYLOAD['weights'], map_location='cpu')",
        "    state_dict = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint",
        "    model.load_state_dict(state_dict, strict=False)",
        "    device = PAYLOAD['device']",
        "    if device == 'gpu' and torch.cuda.is_available():",
        "        model.cuda()",
        "    model.eval()",
        "    predictor = Predictor(model, exp, device=device, fp16=False, legacy=False)",
        "    outputs, img_info = predictor.inference(PAYLOAD['image_path'])",
        "    output = outputs[0] if outputs else None",
        "    ratio = float(img_info.get('ratio', 1.0) or 1.0)",
        "    width = int(img_info.get('width', 0) or 0)",
        "    height = int(img_info.get('height', 0) or 0)",
        "    detections = []",
        "    if output is not None:",
        "        output = output.cpu()",
        "        bboxes = (output[:, 0:4] / ratio).tolist()",
        "        scores = (output[:, 4] * output[:, 5]).tolist()",
        "        classes = output[:, 6].tolist()",
        "        for bbox, score, cls_id in zip(bboxes, scores, classes):",
        "            class_id = int(cls_id)",
        "            class_name = predictor.cls_names[class_id] if 0 <= class_id < len(predictor.cls_names) else f'class_{class_id}'",
        "            detections.append({'class_id': class_id, 'class_name': class_name, 'confidence': float(score), 'bbox': [float(value) for value in bbox]})",
        "    payload = {'predictions': [{'image_path': str(Path(PAYLOAD['image_path']).resolve()), 'width': width, 'height': height, 'names': {index: name for index, name in enumerate(predictor.cls_names)}, 'detections': detections}] }",
        "    Path(PAYLOAD['output_json']).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')",
        "",
        "if __name__ == '__main__':",
        "    main()",
    ]
    script_path.write_text("\n".join(script_lines) + "\n", encoding="utf-8")
    return [sys.executable, str(script_path)], str(output_json)


def _write_yolo_nas_predict_runner(
    *,
    runtime: EcosystemRuntimeInfo,
    weights: str,
    image_path: str,
    conf: float,
    iou: float,
    device: str,
    project_dir: str,
    run_name: str,
    reason_builder: Callable[..., str] | None = None,
) -> tuple[list[str], str]:
    variant = _resolve_yolo_nas_variant(weights)
    if not variant:
        raise RuntimeError(_predict_reason(reason_builder, runtime, weights))

    save_dir = Path(project_dir) / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    output_json = save_dir / f"{Path(image_path).stem}.predictions.json"
    script_path = save_dir / f"{Path(image_path).stem}_yolo_nas_predict.py"
    payload_literal = repr(
        {
            "source_root": _resolve_yolo_nas_source_root(runtime),
            "weights": str(Path(str(weights)).resolve()),
            "image_path": str(Path(str(image_path)).resolve()),
            "variant": variant,
            "conf": float(conf),
            "iou": float(iou),
            "device": "cuda" if _normalize_device(device) != "cpu" else "cpu",
            "use_pretrained_coco": _yolo_nas_uses_pretrained_coco(weights, variant),
            "output_json": str(output_json.resolve()),
        }
    )
    script_lines = [
        "import json",
        "import sys",
        "from pathlib import Path",
        "",
        "import torch",
        "",
        f"PAYLOAD = {payload_literal}",
        "sys.path.insert(0, PAYLOAD['source_root'])",
        "",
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
        "    device = PAYLOAD['device'] if PAYLOAD['device'] == 'cpu' or torch.cuda.is_available() else 'cpu'",
        "    model = model.to(device)",
        "    predictions = model.predict(PAYLOAD['image_path'], conf=PAYLOAD['conf'], iou=PAYLOAD['iou'])",
        "    image_prediction = predictions._images_prediction_lst[0]",
        "    image = image_prediction.image",
        "    height, width = int(image.shape[0]), int(image.shape[1])",
        "    names = {index: name for index, name in enumerate(image_prediction.class_names)}",
        "    detections = []",
        "    prediction = image_prediction.prediction",
        "    for index in range(len(prediction)):",
        "        class_id = int(prediction.labels[index])",
        "        class_name = image_prediction.class_names[class_id] if 0 <= class_id < len(image_prediction.class_names) else f'class_{class_id}'",
        "        bbox = [float(value) for value in prediction.bboxes_xyxy[index].tolist()]",
        "        confidence = float(prediction.confidence[index])",
        "        detections.append({'class_id': class_id, 'class_name': class_name, 'confidence': confidence, 'bbox': bbox})",
        "    payload = {'predictions': [{'image_path': str(Path(PAYLOAD['image_path']).resolve()), 'width': width, 'height': height, 'names': names, 'detections': detections}] }",
        "    Path(PAYLOAD['output_json']).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')",
        "",
        "if __name__ == '__main__':",
        "    main()",
    ]
    script_path.write_text("\n".join(script_lines) + "\n", encoding="utf-8")
    return [runtime_python_executable(runtime), str(script_path)], str(output_json)


def _prediction_payload_to_results(payload: dict[str, Any]) -> list[Any]:
    predictions = list(payload.get("predictions") or [])
    return [_BridgePredictFrameResult(item) for item in predictions]



def _write_darknet_predict_runner(
    *,
    runtime: EcosystemRuntimeInfo,
    weights: str,
    image_path: str,
    conf: float,
    device: str,
    project_dir: str,
    run_name: str,
    reason_builder: Callable[..., str] | None = None,
) -> tuple[list[str], str]:
    family = str(runtime.family or "").strip().lower()
    cfg_file = _resolve_darknet_cfg(runtime, family, weights)
    if not cfg_file:
        raise RuntimeError(_predict_reason(reason_builder, runtime, weights))

    save_dir = Path(project_dir) / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    names_file = Path(_resolve_darknet_names(runtime) or (save_dir / "coco.names"))
    if not names_file.exists():
        names_file.write_text("object\n", encoding="utf-8")
    output_json = save_dir / f"{Path(image_path).stem}.predictions.json"
    data_file = save_dir / "predict.data"
    data_file.write_text(
        "\n".join(
            [
                f"classes = {max(1, len([line for line in names_file.read_text(encoding='utf-8').splitlines() if line.strip()]))}",
                f"names = {names_file.as_posix()}",
                f"backup = {save_dir.as_posix()}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    script_path = save_dir / f"{Path(image_path).stem}_darknet_predict.py"
    payload_literal = repr(
        {
            "entry": runtime.val_entry,
            "data_file": str(data_file.resolve()),
            "cfg_file": str(Path(cfg_file).resolve()),
            "weights": str(Path(str(weights)).resolve()),
            "image_path": str(Path(str(image_path)).resolve()),
            "conf": float(conf),
            "use_gpu": _normalize_device(device) != "cpu" and _darknet_entry_supports_gpu(runtime.val_entry),
            "names_file": str(names_file.resolve()),
            "output_json": str(output_json.resolve()),
        }
    )
    script_lines = [
        "import json",
        "import re",
        "import subprocess",
        "import sys",
        "from pathlib import Path",
        "from PIL import Image",
        "",
        f"PAYLOAD = {payload_literal}",
        "PATTERN = re.compile(r'([^:]+):\\s*([0-9]*\\.?[0-9]+)%\\s*\\(left_x:\\s*([0-9.-]+)\\s*top_y:\\s*([0-9.-]+)\\s*width:\\s*([0-9.-]+)\\s*height:\\s*([0-9.-]+)\\)', re.IGNORECASE)",
        "",
        "def main():",
        "    command = [PAYLOAD['entry'], 'detector', 'test', PAYLOAD['data_file'], PAYLOAD['cfg_file'], PAYLOAD['weights'], PAYLOAD['image_path'], '-thresh', str(PAYLOAD['conf']), '-dont_show', '-ext_output']",
        "    if not PAYLOAD['use_gpu']:",
        "        command.extend(['-gpus', '-1'])",
        "    proc = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace', check=False)",
        "    output = '\\n'.join(part for part in [proc.stdout, proc.stderr] if part)",
        "    names = [line.strip() for line in Path(PAYLOAD['names_file']).read_text(encoding='utf-8').splitlines() if line.strip()]",
        "    with Image.open(PAYLOAD['image_path']) as image:",
        "        width, height = image.size",
        "    detections = []",
        "    for match in PATTERN.finditer(output):",
        "        class_name = match.group(1).strip()",
        "        confidence = float(match.group(2)) / 100.0",
        "        x = float(match.group(3))",
        "        y = float(match.group(4))",
        "        w = float(match.group(5))",
        "        h = float(match.group(6))",
        "        class_id = names.index(class_name) if class_name in names else max(0, len(names))",
        "        if class_id == len(names):",
        "            names.append(class_name)",
        "        detections.append({'class_id': class_id, 'class_name': class_name, 'confidence': confidence, 'bbox': [x, y, x + w, y + h]})",
        "    payload = {'predictions': [{'image_path': str(Path(PAYLOAD['image_path']).resolve()), 'width': width, 'height': height, 'names': {index: name for index, name in enumerate(names)}, 'detections': detections}]}",
        "    Path(PAYLOAD['output_json']).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')",
        "",
        "if __name__ == '__main__':",
        "    main()",
    ]
    script_path.write_text("\n".join(script_lines) + "\n", encoding="utf-8")
    return [sys.executable, str(script_path)], str(output_json)


def _write_ppyoloe_predict_runner(
    *,
    runtime: EcosystemRuntimeInfo,
    weights: str,
    image_path: str,
    conf: float,
    device: str,
    project_dir: str,
    run_name: str,
    reason_builder: Callable[..., str] | None = None,
) -> tuple[list[str], str]:
    runtime_config = _write_ppyoloe_predict_config_file(
        runtime,
        weights=weights,
        device=device,
        project_dir=project_dir,
        run_name=run_name,
        cfg="",
        reason_builder=reason_builder,
    )
    save_dir = Path(project_dir) / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    output_json = save_dir / f"{Path(image_path).stem}.predictions.json"
    script_path = save_dir / f"{Path(image_path).stem}_ppyoloe_predict.py"
    payload_literal = repr(
        {
            "source_root": str(Path(str(runtime.root_dir)).resolve()),
            "config": runtime_config,
            "weights": str(Path(str(weights)).resolve()),
            "image_path": str(Path(str(image_path)).resolve()),
            "draw_threshold": float(conf),
            "device": "gpu" if _normalize_device(device) != "cpu" else "cpu",
            "output_json": str(output_json.resolve()),
        }
    )
    script_lines = [
        "import json",
        "import sys",
        "from pathlib import Path",
        "from PIL import Image",
        "",
        f"PAYLOAD = {payload_literal}",
        "sys.path.insert(0, PAYLOAD['source_root'])",
        "",
        "import paddle",
        "from ppdet.core.workspace import load_config, merge_config",
        "from ppdet.engine import Trainer",
        "",
        "def main():",
        "    if PAYLOAD['device'] == 'gpu' and paddle.is_compiled_with_cuda():",
        "        paddle.set_device('gpu')",
        "    else:",
        "        paddle.set_device('cpu')",
        "    cfg = load_config(PAYLOAD['config'])",
        "    merge_config({'weights': PAYLOAD['weights'], 'use_gpu': PAYLOAD['device'] == 'gpu'})",
        "    if 'use_gpu' not in cfg:",
        "        cfg.use_gpu = PAYLOAD['device'] == 'gpu'",
        "    trainer = Trainer(cfg, mode='test')",
        "    trainer.load_weights(cfg.weights)",
        "    output_dir = str(Path(PAYLOAD['output_json']).parent)",
        "    trainer.predict([PAYLOAD['image_path']], draw_threshold=PAYLOAD['draw_threshold'], output_dir=output_dir, save_results=True, visualize=False, save_threshold=PAYLOAD['draw_threshold'], do_eval=False)",
        "    bbox_file = Path(output_dir) / 'bbox.json'",
        "    items = json.loads(bbox_file.read_text(encoding='utf-8')) if bbox_file.exists() else []",
        "    with Image.open(PAYLOAD['image_path']) as image:",
        "        width, height = image.size",
        "    detections = []",
        "    names = {}",
        "    for item in items:",
        "        class_id = int(item.get('category_id', 0) or 0)",
        "        names[class_id] = names.get(class_id, f'class_{class_id}')",
        "        bbox = item.get('bbox', [0.0, 0.0, 0.0, 0.0])",
        "        x, y, w, h = [float(value) for value in bbox]",
        "        detections.append({'class_id': class_id, 'class_name': names[class_id], 'confidence': float(item.get('score', 0.0) or 0.0), 'bbox': [x, y, x + w, y + h]})",
        "    payload = {'predictions': [{'image_path': str(Path(PAYLOAD['image_path']).resolve()), 'width': width, 'height': height, 'names': {str(key): value for key, value in names.items()}, 'detections': detections}]}",
        "    Path(PAYLOAD['output_json']).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')",
        "",
        "if __name__ == '__main__':",
        "    main()",
    ]
    script_path.write_text("\n".join(script_lines) + "\n", encoding="utf-8")
    return [sys.executable, str(script_path)], str(output_json)



__all__ = [
    "_collect_prediction_images",
    "_ecosystem_predict_project_dir",
    "_prediction_payload_to_results",
    "_resolve_darknet_names",
    "_resolve_ppyoloe_export_entry",
    "_resolve_ppyoloe_infer_entry",
    "_resolve_yolor_detect_entry",
    "_resolve_yolor_names",
    "_resolve_yolo_nas_source_root",
    "_resolve_yolox_demo_entry",
    "_write_darknet_predict_runner",
    "_write_ppyoloe_predict_config_file",
    "_write_ppyoloe_predict_runner",
    "_write_yolo_nas_predict_runner",
    "_write_yolor_predict_runner",
    "_write_yolox_predict_runner",
]
