#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Training and validation command builders for YOLO ecosystem bridges."""
from __future__ import annotations

from pathlib import Path
import re
import sys

from yolov8.utils.yolo_ecosystem_runtime import EcosystemRuntimeInfo
from yolov8.utils.yolo_ecosystem_runtime_python import runtime_python_executable
from yolov8.adapters.yolo_ecosystem_bridge_common import (
    _collect_dataset_images,
    _darknet_entry_command,
    _darknet_entry_supports_gpu,
    _dataset_root,
    _ecosystem_project_dir,
    _ecosystem_run_name,
    _extract_dataset_names,
    _load_dataset_yaml,
    _normalize_device,
    _prepare_yolox_dataset,
    _resolve_darknet_cfg,
    _resolve_dataset_entry,
    _resolve_paddle_visible_devices,
    _resolve_ppyoloe_cfg,
    _resolve_yolor_cfg,
    _resolve_yolor_hyp,
    _resolve_yolo_nas_recipe_name,
    _resolve_yolo_nas_variant,
    _resolve_yolo_nas_visible_devices,
    _resolve_yolox_visible_devices,
    _write_list_file,
    _write_yolox_exp_file,
    _yolo_nas_uses_pretrained_coco,
)
from yolov8.adapters.yolo_ecosystem_bridge_readiness import (
    build_ecosystem_bridge_reason,
    ecosystem_bridge_ready,
)


_DARKNET_MAP50_RE = re.compile(r"mAP@0\.50\)\s*=\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)
_DARKNET_PRECISION_RE = re.compile(r"precision\s*=\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)
_DARKNET_RECALL_RE = re.compile(r"recall\s*=\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)


def _write_yolo_nas_runner(
    *,
    runtime: EcosystemRuntimeInfo,
    weights: str,
    data: str,
    imgsz: int,
    epochs: int,
    batch: int,
    device: str,
    project_dir: str,
    run_name: str,
    mode: str,
    resume: bool = False,
    workers: int | None = None,
) -> tuple[list[str], str]:
    variant = _resolve_yolo_nas_variant(weights)
    if not variant:
        raise RuntimeError("当前只支持 yolo_nas_s/m/l 这三类 YOLO-NAS detect 权重。")

    worker_count = max(0, int(workers if workers is not None else 0))
    _visible_devices, use_gpu = _resolve_yolo_nas_visible_devices(device)
    recipe_name = _resolve_yolo_nas_recipe_name(variant)
    save_dir = Path(project_dir) / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "variant": variant,
        "weights": str(Path(str(weights)).resolve()),
        "data": str(Path(str(data)).resolve()),
        "imgsz": int(imgsz),
        "epochs": max(1, int(epochs)),
        "batch": max(1, int(batch)),
        "project_dir": str(Path(project_dir).resolve()),
        "run_name": run_name,
        "mode": mode,
        "resume": bool(resume),
        "workers": worker_count,
        "use_gpu": bool(use_gpu),
        "recipe_name": recipe_name,
        "use_pretrained_coco": _yolo_nas_uses_pretrained_coco(weights, variant),
    }
    payload_literal = repr(payload)
    script_path = save_dir / f"{variant}_{mode}_runtime.py"
    script_lines = [
        "from pathlib import Path",
        "",
        "import yaml",
        "from omegaconf import OmegaConf",
        "",
        "from super_gradients import init_trainer",
        "from super_gradients.common.environment.cfg_utils import load_recipe",
        "from super_gradients.common.object_names import Dataloaders",
        "from super_gradients.training import Trainer",
        "from super_gradients.training import dataloaders, models",
        "from super_gradients.training.metrics.detection_metrics import DetectionMetrics_050, DetectionMetrics_050_095",
        "",
        f"PAYLOAD = {payload_literal}",
        "",
        "def _resolve_root(base_dir: Path, root_value) -> Path:",
        "    if root_value:",
        "        candidate = Path(str(root_value))",
        "        if candidate.is_absolute():",
        "            return candidate.resolve()",
        "        return (base_dir / candidate).resolve()",
        "    return base_dir.resolve()",
        "",
        "def _load_dataset():",
        "    data_path = Path(PAYLOAD['data']).resolve()",
        "    payload = yaml.safe_load(data_path.read_text(encoding='utf-8')) or {}",
        "    base_dir = data_path.parent.resolve()",
        "    root_dir = _resolve_root(base_dir, payload.get('path'))",
        "",
        "    def _resolve_entry(name: str) -> Path:",
        "        raw = payload.get(name)",
        "        if raw in (None, ''):",
        "            raise RuntimeError(f'Missing dataset entry: {name}')",
        "        candidate = Path(str(raw))",
        "        if not candidate.is_absolute():",
        "            candidate = (root_dir / candidate).resolve()",
        "        return candidate",
        "",
        "    def _resolve_labels_dir(images_dir: Path) -> Path:",
        "        parts = list(images_dir.parts)",
        "        for index, part in enumerate(parts):",
        "            if part.lower() == 'images':",
        "                label_parts = parts.copy()",
        "                label_parts[index] = 'labels'",
        "                return Path(*label_parts)",
        "        return root_dir / 'labels' / images_dir.name",
        "",
        "    names_value = payload.get('names')",
        "    if isinstance(names_value, dict):",
        "        class_names = [str(name) for _, name in sorted(names_value.items(), key=lambda item: int(item[0]))]",
        "    elif isinstance(names_value, (list, tuple)):",
        "        class_names = [str(name) for name in names_value]",
        "    else:",
        "        class_count = int(payload.get('nc', 1) or 1)",
        "        class_names = [f'class_{index}' for index in range(class_count)]",
        "",
        "    train_images_dir = _resolve_entry('train')",
        "    val_images_dir = _resolve_entry('val')",
        "    train_labels_dir = _resolve_labels_dir(train_images_dir)",
        "    val_labels_dir = _resolve_labels_dir(val_images_dir)",
        "    return {",
        "        'root_dir': root_dir,",
        "        'train_images_dir': train_images_dir,",
        "        'train_labels_dir': train_labels_dir,",
        "        'val_images_dir': val_images_dir,",
        "        'val_labels_dir': val_labels_dir,",
        "        'class_names': class_names,",
        "    }",
        "",
        "def _build_loader(dataset_meta: dict, *, train: bool):",
        "    images_dir = dataset_meta['train_images_dir' if train else 'val_images_dir']",
        "    labels_dir = dataset_meta['train_labels_dir' if train else 'val_labels_dir']",
        "    dataset_params = {",
        "        'data_dir': str(dataset_meta['root_dir']),",
        "        'images_dir': str(images_dir.relative_to(dataset_meta['root_dir'])),",
        "        'labels_dir': str(labels_dir.relative_to(dataset_meta['root_dir'])),",
        "        'classes': dataset_meta['class_names'],",
        "        'input_dim': [int(PAYLOAD['imgsz']), int(PAYLOAD['imgsz'])],",
        "        'ignore_empty_annotations': True,",
        "    }",
        "    dataloader_params = {",
        "        'batch_size': max(1, int(PAYLOAD['batch'])),",
        "        'num_workers': max(0, int(PAYLOAD['workers'])),",
        "        'shuffle': bool(train),",
        "        'drop_last': False,",
        "        'pin_memory': bool(PAYLOAD['use_gpu']),",
        "    }",
        "    dataloader_name = Dataloaders.COCO_DETECTION_YOLO_FORMAT_TRAIN if train else Dataloaders.COCO_DETECTION_YOLO_FORMAT_VAL",
        "    return dataloaders.get(name=dataloader_name, dataset_params=dataset_params, dataloader_params=dataloader_params)",
        "",
        "def _build_training_params():",
        "    cfg = load_recipe(config_name=PAYLOAD['recipe_name'])",
        "    training_params = OmegaConf.to_container(cfg.training_hyperparams, resolve=True)",
        "    training_params['max_epochs'] = max(1, int(PAYLOAD['epochs']))",
        "    training_params['mixed_precision'] = False",
        "    training_params['average_best_models'] = False",
        "    training_params['save_ckpt_epoch_list'] = [1]",
        "    training_params['silent_mode'] = True",
        "    training_params['resume'] = bool(PAYLOAD['resume'])",
        "    if PAYLOAD['resume']:",
        "        training_params['resume_path'] = PAYLOAD['weights']",
        "    return training_params",
        "",
        "def _build_model(num_classes: int):",
        "    model_kwargs = {'model_name': PAYLOAD['variant'], 'num_classes': num_classes}",
        "    if PAYLOAD['resume'] or not PAYLOAD['use_pretrained_coco']:",
        "        model_kwargs['checkpoint_path'] = PAYLOAD['weights']",
        "    else:",
        "        model_kwargs['pretrained_weights'] = 'coco'",
        "    return models.get(**model_kwargs)",
        "",
        "def _build_metrics(model, num_classes: int):",
        "    callback = model.get_post_prediction_callback(",
        "        conf=0.01,",
        "        iou=0.7,",
        "        nms_top_k=1000,",
        "        max_predictions=300,",
        "        multi_label_per_box=False,",
        "        class_agnostic_nms=False,",
        "    )",
        "    common = dict(post_prediction_callback=callback, num_cls=num_classes, normalize_targets=True)",
        "    return [DetectionMetrics_050_095(**common), DetectionMetrics_050(**common)]",
        "",
        "def _emit_metrics(metrics: dict):",
        "    precision = float(metrics.get('Precision@0.50:0.95', metrics.get('Precision@0.50', 0.0)) or 0.0)",
        "    recall = float(metrics.get('Recall@0.50:0.95', metrics.get('Recall@0.50', 0.0)) or 0.0)",
        "    map50 = float(metrics.get('mAP@0.50', metrics.get('mAP@0.50:0.95', 0.0)) or 0.0)",
        "    map5095 = float(metrics.get('mAP@0.50:0.95', metrics.get('mAP@0.50', 0.0)) or 0.0)",
        "    print(f'Precision={precision:.4f}')",
        "    print(f'Recall={recall:.4f}')",
        "    print(f'mAP50={map50:.4f}')",
        "    print(f'mAP50-95={map5095:.4f}')",
        "",
        "def main():",
        "    init_trainer()",
        "    dataset_meta = _load_dataset()",
        "    num_classes = len(dataset_meta['class_names'])",
        "    model = _build_model(num_classes)",
        "    metrics = _build_metrics(model, num_classes)",
        "    val_loader = _build_loader(dataset_meta, train=False)",
        "    trainer = Trainer(experiment_name=PAYLOAD['run_name'], ckpt_root_dir=PAYLOAD['project_dir'])",
        "    if PAYLOAD['mode'] == 'train':",
        "        train_loader = _build_loader(dataset_meta, train=True)",
        "        training_params = _build_training_params()",
        "        training_params['valid_metrics_list'] = metrics",
        "        training_params['metric_to_watch'] = 'mAP@0.50:0.95'",
        "        training_params['greater_metric_to_watch_is_better'] = True",
        "        trainer.train(model=model, training_params=training_params, train_loader=train_loader, valid_loader=val_loader)",
        "        return",
        "    metrics = trainer.test(",
        "        model=model,",
        "        test_loader=val_loader,",
        "        test_metrics_list=metrics,",
        "        silent_mode=True,",
        "        use_ema_net=False,",
        "    )",
        "    _emit_metrics(metrics or {})",
        "",
        "if __name__ == '__main__':",
        "    main()",
    ]
    script_path.write_text("\n".join(script_lines) + "\n", encoding="utf-8")
    return [runtime_python_executable(runtime), str(script_path)], variant

def _write_ppyoloe_config_file(
    runtime: EcosystemRuntimeInfo,
    *,
    weights: str,
    data: str,
    epochs: int,
    batch: int,
    device: str,
    project_dir: str,
    run_name: str,
    cfg: str = "",
) -> str:
    resolved_cfg = _resolve_ppyoloe_cfg(runtime, weights, explicit_cfg=cfg)
    if not resolved_cfg:
        raise RuntimeError(build_ecosystem_bridge_reason(runtime, model_path=weights))

    dataset_dir, num_classes = _prepare_yolox_dataset(
        data=data,
        project_dir=project_dir,
        run_name=f"{run_name}_ppyoloe",
    )
    save_dir = Path(project_dir) / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    config_file = save_dir / "ppyoloe_runtime.yml"
    use_gpu = _resolve_paddle_visible_devices(device)[1]
    config_file.write_text(
        "\n".join(
            [
                "_BASE_:",
                f"  - {Path(resolved_cfg).resolve().as_posix()}",
                "",
                f"num_classes: {int(num_classes)}",
                f"epoch: {max(1, int(epochs))}",
                "log_iter: 1",
                "snapshot_epoch: 1",
                f"save_dir: {save_dir.resolve().as_posix()}",
                f"weights: {Path(str(weights)).resolve().as_posix()}",
                f"pretrain_weights: {Path(str(weights)).resolve().as_posix()}",
                "",
                "TrainDataset:",
                "  !COCODataSet",
                "    image_dir: train2017",
                "    anno_path: annotations/instances_train2017.json",
                f"    dataset_dir: {Path(dataset_dir).resolve().as_posix()}",
                "    data_fields: ['image', 'gt_bbox', 'gt_class', 'is_crowd']",
                "",
                "EvalDataset:",
                "  !COCODataSet",
                "    image_dir: val2017",
                "    anno_path: annotations/instances_val2017.json",
                f"    dataset_dir: {Path(dataset_dir).resolve().as_posix()}",
                "",
                "TestDataset:",
                "  !ImageFolder",
                "    anno_path: annotations/instances_val2017.json",
                f"    dataset_dir: {Path(dataset_dir).resolve().as_posix()}",
                "",
                "TrainReader:",
                f"  batch_size: {max(1, int(batch))}",
                "",
                "EvalReader:",
                f"  batch_size: {max(1, int(batch))}",
                "",
                f"use_gpu: {'true' if use_gpu else 'false'}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return str(config_file)

def _prepare_darknet_dataset(
    runtime: EcosystemRuntimeInfo,
    *,
    family: str,
    data: str,
    project_dir: str,
    run_name: str,
) -> tuple[str, str]:
    payload, base_dir = _load_dataset_yaml(data)
    root = _dataset_root(base_dir, payload)
    train_entry = _resolve_dataset_entry(root, base_dir, payload, "train")
    val_entry = _resolve_dataset_entry(root, base_dir, payload, "val")
    train_images = _collect_dataset_images(train_entry)
    val_images = _collect_dataset_images(val_entry)
    class_names = _extract_dataset_names(payload)

    stage_root = Path(project_dir) / run_name / "_darknet_dataset"
    backup_dir = Path(project_dir) / run_name / "weights"
    stage_root.mkdir(parents=True, exist_ok=True)
    backup_dir.mkdir(parents=True, exist_ok=True)

    names_file = stage_root / "obj.names"
    train_file = stage_root / "train.txt"
    val_file = stage_root / "val.txt"
    data_file = stage_root / "obj.data"

    _write_list_file(names_file, class_names)
    _write_list_file(train_file, train_images)
    _write_list_file(val_file, val_images)
    data_file.write_text(
        "\n".join(
            [
                f"classes = {len(class_names)}",
                f"train = {train_file}",
                f"valid = {val_file}",
                f"names = {names_file}",
                f"backup = {backup_dir}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return str(data_file), str(backup_dir)

def _write_darknet_train_cfg(
    source_cfg: str,
    *,
    project_dir: str,
    run_name: str,
    imgsz: int,
    max_batches: int,
) -> str:
    source_path = Path(source_cfg).resolve()
    target_path = Path(project_dir) / run_name / f"{source_path.stem}_smoke.cfg"
    target_path.parent.mkdir(parents=True, exist_ok=True)

    original = source_path.read_text(encoding="utf-8")
    patched = re.sub(r"(?m)^batch=\d+\s*$", "batch=8", original, count=1)
    patched = re.sub(r"(?m)^subdivisions=\d+\s*$", "subdivisions=8", patched, count=1)
    patched = re.sub(r"(?m)^width=\d+\s*$", f"width={int(imgsz)}", patched, count=1)
    patched = re.sub(r"(?m)^height=\d+\s*$", f"height={int(imgsz)}", patched, count=1)
    patched = re.sub(r"(?m)^max_batches=\d+\s*$", f"max_batches={max(1, int(max_batches))}", patched, count=1)
    target_path.write_text(patched, encoding="utf-8")
    return str(target_path)

def _normalize_ratio(value: str | float) -> float:
    numeric = float(value)
    if numeric > 1.0:
        numeric /= 100.0
    return round(max(numeric, 0.0), 4)

def _parse_darknet_validation_metrics(output_text: str) -> dict[str, float]:
    metrics = {
        "mAP50": 0.0,
        "mAP50-95": 0.0,
        "Precision": 0.0,
        "Recall": 0.0,
    }
    map_match = _DARKNET_MAP50_RE.search(output_text)
    if map_match:
        metrics["mAP50"] = _normalize_ratio(map_match.group(1))
    precision_match = _DARKNET_PRECISION_RE.search(output_text)
    if precision_match:
        metrics["Precision"] = _normalize_ratio(precision_match.group(1))
    recall_match = _DARKNET_RECALL_RE.search(output_text)
    if recall_match:
        metrics["Recall"] = _normalize_ratio(recall_match.group(1))
    return metrics

def build_ecosystem_train_command(
    runtime: EcosystemRuntimeInfo,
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
    enable_map: bool = True,
) -> tuple[list[str], str]:
    if not ecosystem_bridge_ready(runtime.family, runtime=runtime, model_path=weights):
        raise RuntimeError(build_ecosystem_bridge_reason(runtime, model_path=weights))

    family = str(runtime.family or "").strip().lower()
    project = project_dir or _ecosystem_project_dir("train")
    name = run_name or _ecosystem_run_name(weights, "ecosystem_train")

    if family == "yolor":
        resolved_cfg = _resolve_yolor_cfg(runtime, weights, explicit_cfg=cfg)
        resolved_hyp = _resolve_yolor_hyp(runtime, int(imgsz), explicit_hyp=hyp)
        worker_count = max(0, int(workers if workers is not None else 0))
        command = [
            sys.executable,
            runtime.train_entry,
            "--weights",
            str(weights),
            "--data",
            str(data),
            "--epochs",
            str(int(epochs)),
            "--device",
            _normalize_device(device),
            "--project",
            str(project),
            "--name",
            name,
            "--exist-ok",
            "--img",
            str(int(imgsz)),
            str(int(imgsz)),
            "--batch-size",
            str(int(batch)),
            "--workers",
            str(worker_count),
        ]
        if resolved_cfg:
            command.extend(["--cfg", resolved_cfg])
        if resolved_hyp:
            command.extend(["--hyp", resolved_hyp])
        if resume:
            command.append("--resume")
        return command, str(Path(project) / name)

    if family in {"yolov3", "yolov4"}:
        resolved_cfg = _resolve_darknet_cfg(runtime, family, weights, explicit_cfg=cfg)
        data_file, backup_dir = _prepare_darknet_dataset(
            runtime,
            family=family,
            data=data,
            project_dir=str(project),
            run_name=name,
        )
        train_cfg = _write_darknet_train_cfg(
            resolved_cfg,
            project_dir=str(project),
            run_name=name,
            imgsz=int(imgsz),
            max_batches=max(1, int(epochs)),
        )
        command = _darknet_entry_command(runtime.train_entry) + [
            "detector",
            "train",
            data_file,
            train_cfg,
            str(weights),
            "-dont_show",
        ]
        if enable_map:
            command.append("-map")
        normalized_device = _normalize_device(device)
        if not _darknet_entry_supports_gpu(runtime.train_entry):
            command.extend(["-gpus", "-1"])
        elif normalized_device == "cpu":
            command.extend(["-gpus", "-1"])
        elif normalized_device:
            command.extend(["-gpus", normalized_device])
        return command, str(Path(project) / name)

    if family == "yolox":
        _visible_devices, device_count = _resolve_yolox_visible_devices(device)
        exp_file = _write_yolox_exp_file(
            runtime=runtime,
            weights=weights,
            data=data,
            imgsz=imgsz,
            epochs=epochs,
            workers=workers,
            project_dir=str(project),
            run_name=name,
        )
        command = [
            sys.executable,
            runtime.train_entry,
            "-f",
            exp_file,
            "-d",
            str(device_count),
            "-b",
            str(int(batch)),
            "-c",
            str(weights),
            "--experiment-name",
            name,
        ]
        if resume:
            command.append("--resume")
        return command, str(Path(project) / name)

    if family == "yolo_nas":
        command, _variant = _write_yolo_nas_runner(
            runtime=runtime,
            weights=weights,
            data=data,
            imgsz=imgsz,
            epochs=epochs,
            batch=batch,
            device=device,
            project_dir=str(project),
            run_name=name,
            mode="train",
            resume=resume,
            workers=workers,
        )
        return command, str(Path(project) / name)


    if family == "ppyoloe":
        runtime_config = _write_ppyoloe_config_file(
            runtime,
            weights=weights,
            data=data,
            epochs=epochs,
            batch=batch,
            device=device,
            project_dir=str(project),
            run_name=name,
            cfg=cfg,
        )
        command = [
            sys.executable,
            runtime.train_entry,
            "-c",
            runtime_config,
        ]
        if resume:
            command.append("--resume")
        return command, str(Path(project) / name)

    raise AssertionError(
        f"Bridge readiness accepted unsupported training family: {runtime.display_name} ({family})"
    )

def build_ecosystem_val_command(
    runtime: EcosystemRuntimeInfo,
    *,
    weights: str,
    data: str,
    imgsz: int,
    batch: int,
    device: str,
    run_name: str = "",
    project_dir: str = "",
    cfg: str = "",
) -> tuple[list[str], str]:
    if not ecosystem_bridge_ready(runtime.family, runtime=runtime, model_path=weights):
        raise RuntimeError(build_ecosystem_bridge_reason(runtime, model_path=weights))

    family = str(runtime.family or "").strip().lower()
    project = project_dir or _ecosystem_project_dir("val")
    name = run_name or _ecosystem_run_name(weights, "ecosystem_val")

    if family == "yolor":
        resolved_cfg = _resolve_yolor_cfg(runtime, weights, explicit_cfg=cfg)
        command = [
            sys.executable,
            runtime.val_entry,
            "--data",
            str(data),
            "--weights",
            str(weights),
            "--img",
            str(int(imgsz)),
            "--batch-size",
            str(int(batch)),
            "--device",
            _normalize_device(device),
            "--task",
            "val",
            "--project",
            str(project),
            "--name",
            name,
            "--exist-ok",
        ]
        if resolved_cfg:
            command.extend(["--cfg", resolved_cfg])
        return command, str(Path(project) / name)

    if family in {"yolov3", "yolov4"}:
        resolved_cfg = _resolve_darknet_cfg(runtime, family, weights, explicit_cfg=cfg)
        data_file, _backup_dir = _prepare_darknet_dataset(
            runtime,
            family=family,
            data=data,
            project_dir=str(project),
            run_name=name,
        )
        command = _darknet_entry_command(runtime.val_entry) + [
            "detector",
            "map",
            data_file,
            resolved_cfg,
            str(weights),
            "-dont_show",
        ]
        normalized_device = _normalize_device(device)
        if not _darknet_entry_supports_gpu(runtime.val_entry):
            command.extend(["-gpus", "-1"])
        elif normalized_device == "cpu":
            command.extend(["-gpus", "-1"])
        elif normalized_device:
            command.extend(["-gpus", normalized_device])
        return command, str(Path(project) / name)

    if family == "yolox":
        _visible_devices, device_count = _resolve_yolox_visible_devices(device)
        exp_file = _write_yolox_exp_file(
            runtime=runtime,
            weights=weights,
            data=data,
            imgsz=imgsz,
            epochs=1,
            workers=0,
            project_dir=str(project),
            run_name=name,
        )
        command = [
            sys.executable,
            runtime.val_entry,
            "-f",
            exp_file,
            "-d",
            str(device_count),
            "-b",
            str(int(batch)),
            "-c",
            str(weights),
            "--experiment-name",
            name,
            "--tsize",
            str(int(imgsz)),
        ]
        return command, str(Path(project) / name)

    if family == "yolo_nas":
        command, _variant = _write_yolo_nas_runner(
            runtime=runtime,
            weights=weights,
            data=data,
            imgsz=imgsz,
            epochs=1,
            batch=batch,
            device=device,
            project_dir=str(project),
            run_name=name,
            mode="val",
            workers=0,
        )
        return command, str(Path(project) / name)


    if family == "ppyoloe":
        runtime_config = _write_ppyoloe_config_file(
            runtime,
            weights=weights,
            data=data,
            epochs=1,
            batch=batch,
            device=device,
            project_dir=str(project),
            run_name=name,
            cfg=cfg,
        )
        command = [
            sys.executable,
            runtime.val_entry,
            "-c",
            runtime_config,
            "-o",
            f"weights={Path(str(weights)).resolve().as_posix()}",
        ]
        return command, str(Path(project) / name)

    raise AssertionError(
        f"Bridge readiness accepted unsupported validation family: {runtime.display_name} ({family})"
    )
