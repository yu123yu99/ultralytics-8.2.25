#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prediction runner templates for legacy YOLO runtimes."""
from __future__ import annotations

from pathlib import Path


def _normalize_legacy_task(task_type: str | None) -> str:
    normalized = str(task_type or "").strip().lower().replace("-", "_")
    return normalized if normalized in {"detect", "classify", "segment"} else "detect"


def legacy_predict_project_dir(task_type: str = "detect") -> str:
    normalized_task = _normalize_legacy_task(task_type)
    suffix_map = {
        "detect": "",
        "classify": "-cls",
        "segment": "-seg",
    }
    return str(Path("runs") / f"predict{suffix_map.get(normalized_task, '')}")


def build_legacy_classify_predict_runner_script_lines(payload_literal: str) -> list[str]:
    return [
        "import json",
        "import sys",
        "from pathlib import Path",
        "",
        "import cv2",
        "import torch",
        "import torch.nn.functional as F",
        "",
        f"PAYLOAD = {payload_literal}",
        "sys.path.insert(0, PAYLOAD['module_root'])",
        "sys.path.insert(0, PAYLOAD['runtime_root'])",
        "",
        "from models.common import DetectMultiBackend",
        "from utils.augmentations import classify_transforms",
        "from utils.dataloaders import LoadImages",
        "from utils.general import check_img_size",
        "from utils.torch_utils import select_device",
        "",
        "def _to_name_map(raw_names):",
        "    if isinstance(raw_names, dict):",
        "        return {str(key): str(value) for key, value in raw_names.items()}",
        "    return {str(index): str(value) for index, value in enumerate(list(raw_names))}",
        "",
        "def main():",
        "    device = select_device(PAYLOAD['device'])",
        "    model = DetectMultiBackend(PAYLOAD['weights'], device=device, dnn=False, fp16=False)",
        "    stride = model.stride",
        "    names = model.names",
        "    pt = model.pt",
        "    imgsz = check_img_size((int(PAYLOAD['imgsz']), int(PAYLOAD['imgsz'])), s=stride)",
        "    dataset = LoadImages(PAYLOAD['image_path'], img_size=imgsz, transforms=classify_transforms(imgsz[0]))",
        "    model.warmup(imgsz=(1 if pt else 1, 3, *imgsz))",
        "    predictions = []",
        "    for path, im, im0s, vid_cap, s in dataset:",
        "        im = torch.tensor(im).to(model.device)",
        "        im = im.float()",
        "        if len(im.shape) == 3:",
        "            im = im[None]",
        "        logits = model(im)",
        "        probabilities = F.softmax(logits, dim=1)",
        "        for prob in probabilities:",
        "            top5_indices = prob.argsort(0, descending=True)[:5].tolist()",
        "            top5 = []",
        "            for index in top5_indices:",
        "                class_name = names[index] if not isinstance(names, dict) else names.get(index, names.get(str(index), f'class_{index}'))",
        "                top5.append({'class_id': int(index), 'class_name': str(class_name), 'confidence': float(prob[index].item())})",
        "            height = int(im0s.shape[0])",
        "            width = int(im0s.shape[1])",
        "            if PAYLOAD['save']:",
        "                rendered = im0s.copy()",
        "                for row, item in enumerate(top5):",
        "                    text = f\"{item['class_name']} {item['confidence']:.2f}\"",
        "                    cv2.putText(rendered, text, (16, 30 + row * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)",
        "                cv2.imwrite(str(Path(PAYLOAD['output_json']).parent / Path(path).name), rendered)",
        "            predictions.append({'task_type': 'classify', 'image_path': str(Path(path).resolve()), 'width': width, 'height': height, 'names': _to_name_map(names), 'top5': top5})",
        "    Path(PAYLOAD['output_json']).write_text(json.dumps({'predictions': predictions}, ensure_ascii=False, indent=2), encoding='utf-8')",
        "",
        "if __name__ == '__main__':",
        "    main()",
    ]


def build_legacy_detect_like_predict_runner_script_lines(payload_literal: str) -> list[str]:
    return [
        "import json",
        "import sys",
        "from pathlib import Path",
        "",
        "import cv2",
        "import torch",
        "",
        f"PAYLOAD = {payload_literal}",
        "sys.path.insert(0, PAYLOAD['module_root'])",
        "sys.path.insert(0, PAYLOAD['runtime_root'])",
        "",
        "from models.common import DetectMultiBackend",
        "from utils.dataloaders import LoadImages",
        "from utils.general import check_img_size, non_max_suppression, scale_boxes",
        "from utils.torch_utils import select_device",
        "",
        "def _to_name_map(raw_names):",
        "    if isinstance(raw_names, dict):",
        "        return {str(key): str(value) for key, value in raw_names.items()}",
        "    return {str(index): str(value) for index, value in enumerate(list(raw_names))}",
        "",
        "def main():",
        "    device = select_device(PAYLOAD['device'])",
        "    model = DetectMultiBackend(PAYLOAD['weights'], device=device, dnn=False, fp16=False)",
        "    stride = model.stride",
        "    names = model.names",
        "    pt = model.pt",
        "    imgsz = check_img_size((int(PAYLOAD['imgsz']), int(PAYLOAD['imgsz'])), s=stride)",
        "    dataset = LoadImages(PAYLOAD['image_path'], img_size=imgsz, stride=stride, auto=pt)",
        "    model.warmup(imgsz=(1 if pt else 1, 3, *imgsz))",
        "    predictions = []",
        "    for path, im, im0s, vid_cap, s in dataset:",
        "        im = torch.from_numpy(im).to(model.device)",
        "        im = im.float() / 255.0",
        "        if len(im.shape) == 3:",
        "            im = im[None]",
        "        raw = model(im)",
        "        pred = raw[0] if isinstance(raw, (tuple, list)) else raw",
        "        pred = non_max_suppression(pred, PAYLOAD['conf'], PAYLOAD['iou'], max_det=1000, nm=32 if PAYLOAD['task_type'] == 'segment' else 0)",
        "        for det in pred:",
        "            image = im0s.copy()",
        "            width = int(image.shape[1])",
        "            height = int(image.shape[0])",
        "            detections = []",
        "            if len(det):",
        "                det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], image.shape).round()",
        "                for row in det[:, :6].tolist():",
        "                    x1, y1, x2, y2, score, cls_id = row",
        "                    cls_id = int(cls_id)",
        "                    class_name = names[cls_id] if not isinstance(names, dict) else names.get(cls_id, names.get(str(cls_id), f'class_{cls_id}'))",
        "                    detections.append({'class_id': cls_id, 'class_name': str(class_name), 'confidence': float(score), 'bbox': [float(x1), float(y1), float(x2), float(y2)]})",
        "                    if PAYLOAD['save']:",
        "                        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)",
        '                        cv2.putText(image, f"{class_name} {float(score):.2f}", (int(x1), max(18, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)',
        "            if PAYLOAD['save']:",
        "                cv2.imwrite(str(Path(PAYLOAD['output_json']).parent / Path(path).name), image)",
        "            predictions.append({'task_type': PAYLOAD['task_type'], 'image_path': str(Path(path).resolve()), 'width': width, 'height': height, 'names': _to_name_map(names), 'detections': detections})",
        "    Path(PAYLOAD['output_json']).write_text(json.dumps({'predictions': predictions}, ensure_ascii=False, indent=2), encoding='utf-8')",
        "",
        "if __name__ == '__main__':",
        "    main()",
    ]


__all__ = [
    "build_legacy_classify_predict_runner_script_lines",
    "build_legacy_detect_like_predict_runner_script_lines",
    "legacy_predict_project_dir",
]
