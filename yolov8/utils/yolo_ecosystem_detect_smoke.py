#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Real detect smoke helpers for bridged external YOLO ecosystem families."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import urllib.request

import torch

from yolov8.config.config_utils import GUIConfigManager
from yolov8.utils.yolo_ecosystem_bridge import (
    run_ecosystem_training,
    run_ecosystem_validation,
)
from yolov8.utils.yolo_ecosystem_runtime import (
    EcosystemRuntimeInfo,
    discover_ecosystem_runtime,
    install_ecosystem_runtime,
)
from yolov8.utils.yolo_legacy_smoke import prepare_legacy_smoke_dataset
from yolov8.utils.yolo_ppyoloe_smoke import run_ppyoloe_runtime_smoke


@dataclass(slots=True)
class EcosystemDetectSmokeCase:
    family: str
    display_name: str
    weights_name: str
    weights_url: str
    imgsz: int = 640
    cfg: str = ""
    hyp: str = ""
    prefers_cuda: bool = False


@dataclass(slots=True)
class EcosystemDetectSmokeResult:
    family: str
    display_name: str
    dataset_yaml: str
    source_weights: str
    train_save_dir: str
    trained_weights: str
    pre_validation_metrics: dict[str, float]
    post_validation_metrics: dict[str, float]


_SMOKE_CASES: dict[str, EcosystemDetectSmokeCase] = {
    "yolor": EcosystemDetectSmokeCase(
        family="yolor",
        display_name="YOLOR",
        weights_name="yolor_csp.pt",
        weights_url="https://github.com/WongKinYiu/yolor/releases/download/weights/yolor_csp.pt",
        imgsz=640,
    ),
    "yolov3": EcosystemDetectSmokeCase(
        family="yolov3",
        display_name="YOLOv3/Darknet",
        weights_name="yolov3-tiny.weights",
        weights_url="https://pjreddie.com/media/files/yolov3-tiny.weights",
        imgsz=256,
    ),
    "yolov4": EcosystemDetectSmokeCase(
        family="yolov4",
        display_name="YOLOv4/Darknet",
        weights_name="yolov4-tiny.weights",
        weights_url="https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights",
        imgsz=256,
    ),
    "yolox": EcosystemDetectSmokeCase(
        family="yolox",
        display_name="YOLOX",
        weights_name="yolox_nano.pth",
        weights_url="https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth",
        imgsz=416,
        prefers_cuda=True,
    ),
}


def _project_root(project_root: str | Path | None = None) -> Path:
    return Path(project_root or Path.cwd()).resolve()


def _weights_dir(project_root: str | Path | None = None) -> Path:
    return _project_root(project_root) / "yolov8" / "weights" / "ecosystem_smoke"


def prepare_ecosystem_detect_smoke_dataset(project_root: str | Path | None = None) -> str:
    return prepare_legacy_smoke_dataset(project_root)


def _download_file(url: str, target: Path, on_step=None) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0:
        if on_step is not None:
            on_step(f"复用已有权重：{target.name}")
        return str(target)
    if on_step is not None:
        on_step(f"下载权重：{target.name}")
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Codex/YOLO-Smoke",
            "Accept": "*/*",
        },
    )
    with urllib.request.urlopen(request) as response, target.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    return str(target)


def ensure_ecosystem_detect_smoke_weights(
    family: str,
    *,
    project_root: str | Path | None = None,
    on_step=None,
) -> tuple[EcosystemDetectSmokeCase, str]:
    normalized_family = str(family or "").strip().lower()
    case = _SMOKE_CASES[normalized_family]
    target = _weights_dir(project_root) / case.weights_name
    return case, _download_file(case.weights_url, target, on_step=on_step)


def _resolve_runtime(
    family: str,
    *,
    config=None,
    project_root: str | Path | None = None,
    auto_install_runtime: bool = True,
    install_requirements: bool = False,
    on_step=None,
) -> EcosystemRuntimeInfo:
    runtime = discover_ecosystem_runtime(family, config=config)
    if runtime.available or not auto_install_runtime:
        return runtime
    if on_step is not None:
        on_step(f"{runtime.display_name}：尝试自动安装官方 runtime")
    install_ecosystem_runtime(
        family,
        config=config,
        project_root=project_root,
        on_step=on_step,
        install_requirements=install_requirements,
    )
    return discover_ecosystem_runtime(family, config=config)


def _resolve_device(case: EcosystemDetectSmokeCase, requested: str) -> str:
    normalized = str(requested or "auto").strip().lower()
    if normalized != "auto":
        return requested
    if bool(getattr(case, "prefers_cuda", False)):
        if not torch.cuda.is_available():
            raise RuntimeError(f"{case.display_name} detect smoke 当前需要 CUDA 设备，本机未检测到可用 CUDA。")
        return "0"
    return "cpu"


def _resolve_trained_weights(family: str, save_dir: str) -> str:
    family = str(family or "").strip().lower()
    weights_dir = Path(save_dir) / "weights"
    if family == "yolox":
        candidates = ("best.pth", "last.pth")
    elif family in {"yolov3", "yolov4"}:
        candidates = ("best.weights", "last.weights")
    else:
        candidates = ("best.pt", "last.pt")
    for name in candidates:
        candidate = weights_dir / name
        if candidate.exists():
            return str(candidate)
    raise RuntimeError(f"未在 {weights_dir} 找到 {family} smoke 训练输出权重。")


def _coerce_metrics(metrics: dict[str, float]) -> dict[str, float]:
    keys = ("mAP50", "mAP50-95", "Precision", "Recall")
    return {key: float(metrics.get(key, 0.0) or 0.0) for key in keys}


def run_ecosystem_detect_runtime_smoke(
    family: str,
    *,
    config=None,
    project_root: str | Path | None = None,
    device: str = "auto",
    epochs: int = 1,
    batch: int = 1,
    on_step=None,
    auto_install_runtime: bool = True,
    install_requirements: bool = False,
    verification_mode: str = "full",
) -> EcosystemDetectSmokeResult:
    normalized_family = str(family or "").strip().lower()
    mode = str(verification_mode or "full").strip().lower()
    if mode not in {"full", "quick"}:
        raise ValueError(f"不支持的 detect smoke 模式：{verification_mode}")
    if normalized_family == "ppyoloe":
        result = run_ppyoloe_runtime_smoke(
            config=config,
            project_root=project_root,
            device=device,
            epochs=epochs,
            batch=batch,
            on_step=on_step,
        )
        return EcosystemDetectSmokeResult(
            family="ppyoloe",
            display_name="PP-YOLOE",
            dataset_yaml=result.dataset_yaml,
            source_weights=result.source_weights,
            train_save_dir=result.train_save_dir,
            trained_weights=result.trained_weights,
            pre_validation_metrics=_coerce_metrics(result.pre_validation_metrics),
            post_validation_metrics=_coerce_metrics(result.post_validation_metrics),
        )

    if normalized_family not in _SMOKE_CASES:
        raise ValueError(f"不支持的外部生态 detect smoke 家族：{family}")

    case = _SMOKE_CASES[normalized_family]
    runtime = _resolve_runtime(
        normalized_family,
        config=config,
        project_root=project_root,
        auto_install_runtime=auto_install_runtime,
        install_requirements=install_requirements,
        on_step=on_step,
    )
    if not runtime.available:
        raise RuntimeError(runtime.describe())

    dataset_yaml = prepare_ecosystem_detect_smoke_dataset(project_root)
    smoke_case, weights_path = ensure_ecosystem_detect_smoke_weights(
        normalized_family,
        project_root=project_root,
        on_step=on_step,
    )
    smoke_device = _resolve_device(smoke_case, device)
    run_root = _project_root(project_root) / "runs" / "ecosystem_detect_smoke" / normalized_family
    run_root.mkdir(parents=True, exist_ok=True)

    pre_val_metrics = {"mAP50": 0.0, "mAP50-95": 0.0, "Precision": 0.0, "Recall": 0.0}
    if mode == "full":
        if on_step is not None:
            on_step(f"{smoke_case.display_name}：先执行官方权重验证 smoke")
        pre_val = run_ecosystem_validation(
            runtime,
            weights=weights_path,
            data=dataset_yaml,
            imgsz=smoke_case.imgsz,
            batch=batch,
            device=smoke_device,
            run_name=f"{normalized_family}_preval",
            project_dir=str(run_root / "val"),
            cfg=smoke_case.cfg,
            on_line=lambda line: on_step(line) if on_step is not None else None,
        )
        pre_val_metrics = _coerce_metrics(pre_val.metrics)
    elif on_step is not None:
        on_step(f"{smoke_case.display_name}：快验模式跳过训练前验证，直接验证 train/val 桥接闭环")

    if on_step is not None:
        on_step(f"{smoke_case.display_name}：执行 1 epoch 训练 smoke")
    train_result = run_ecosystem_training(
        runtime,
        weights=weights_path,
        data=dataset_yaml,
        imgsz=smoke_case.imgsz,
        epochs=epochs,
        batch=batch,
        device=smoke_device,
        run_name=f"{normalized_family}_train",
        project_dir=str(run_root / "train"),
        cfg=smoke_case.cfg,
        hyp=smoke_case.hyp,
        workers=0,
        enable_map=normalized_family not in {"yolov3", "yolov4"},
        on_line=lambda line: on_step(line) if on_step is not None else None,
    )
    trained_weights = _resolve_trained_weights(normalized_family, train_result.save_dir)

    if on_step is not None:
        on_step(f"{smoke_case.display_name}：对训练输出执行验证 smoke")
    post_val = run_ecosystem_validation(
        runtime,
        weights=trained_weights,
        data=dataset_yaml,
        imgsz=smoke_case.imgsz,
        batch=batch,
        device=smoke_device,
        run_name=f"{normalized_family}_postval",
        project_dir=str(run_root / "val"),
        cfg=smoke_case.cfg,
        on_line=lambda line: on_step(line) if on_step is not None else None,
    )

    return EcosystemDetectSmokeResult(
        family=normalized_family,
        display_name=smoke_case.display_name,
        dataset_yaml=dataset_yaml,
        source_weights=weights_path,
        train_save_dir=train_result.save_dir,
        trained_weights=trained_weights,
        pre_validation_metrics=pre_val_metrics,
        post_validation_metrics=_coerce_metrics(post_val.metrics),
    )


def run_yolor_runtime_smoke(**kwargs) -> EcosystemDetectSmokeResult:
    return run_ecosystem_detect_runtime_smoke("yolor", **kwargs)


def run_yolov3_runtime_smoke(**kwargs) -> EcosystemDetectSmokeResult:
    return run_ecosystem_detect_runtime_smoke("yolov3", **kwargs)


def run_yolov4_runtime_smoke(**kwargs) -> EcosystemDetectSmokeResult:
    return run_ecosystem_detect_runtime_smoke("yolov4", **kwargs)


def run_yolox_runtime_smoke(**kwargs) -> EcosystemDetectSmokeResult:
    return run_ecosystem_detect_runtime_smoke("yolox", **kwargs)


def run_all_ecosystem_detect_smokes(
    families: tuple[str, ...] = ("yolor", "yolov3", "yolov4", "yolox", "ppyoloe"),
    **kwargs,
) -> list[EcosystemDetectSmokeResult]:
    results: list[EcosystemDetectSmokeResult] = []
    for family in families:
        results.append(run_ecosystem_detect_runtime_smoke(family, **kwargs))
    return results


def default_runtime_config():
    return GUIConfigManager()


__all__ = [
    "EcosystemDetectSmokeCase",
    "EcosystemDetectSmokeResult",
    "default_runtime_config",
    "ensure_ecosystem_detect_smoke_weights",
    "prepare_ecosystem_detect_smoke_dataset",
    "run_all_ecosystem_detect_smokes",
    "run_ecosystem_detect_runtime_smoke",
    "run_yolor_runtime_smoke",
    "run_yolov3_runtime_smoke",
    "run_yolov4_runtime_smoke",
    "run_yolox_runtime_smoke",
]
