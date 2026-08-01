#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ValidatePage 抽出的后台线程。"""
from __future__ import annotations

import json
import logging
import shutil
import threading
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QThread, Signal

from yolov8.config.config_utils import GUIConfigManager
from yolov8.core.raw_inference_runtime import (
    RawInferenceRuntime,
    load_raw_inference_runtime,
)
from yolov8.core.hard_example_export import resolve_validation_image_samples
from yolov8.core.val import build_validation_params
from yolov8.utils.common.file import atomic_write
from yolov8.utils.yolo_family_adapter import (
    build_validation_metric_cards,
    extract_validation_metrics,
    infer_model_family,
    infer_model_task_type,
    load_yolo_family_model,
    task_type_to_label,
)
from yolov8.utils.yolo_legacy_runtime import (
    LEGACY_YOLO_FAMILIES,
    build_legacy_bridge_reason,
    discover_legacy_runtime,
    legacy_task_bridge_ready,
    run_legacy_validation,
)
from yolov8.adapters.yolo_ecosystem_bridge import run_ecosystem_validation
from yolov8.utils.yolo_ecosystem_runtime import (
    EXTERNAL_YOLO_FAMILIES,
    discover_ecosystem_runtime,
)

logger = logging.getLogger(__name__)


class _ValidationCancelled(Exception):
    """Internal marker used to stop validation without reporting an error."""


def _runtime_primary_metric_label(task_type: str) -> str:
    normalized = str(task_type or "").strip().lower()
    if normalized == "classify":
        return "Top1"
    return "mAP50"


def _get_config_value(config, *keys: str, default=None):
    for key in keys:
        value = config.get(key, None)
        if value not in (None, ""):
            return value
    try:
        from yolov8.utils.common.env_config import get_config_manager

        fallback_config = get_config_manager()
        if fallback_config is not config:
            for key in keys:
                value = fallback_config.get(key, None)
                if value not in (None, ""):
                    return value
    except Exception as exc:
        logger.debug("Validation fallback configuration lookup failed: %s", exc)
    return default


def resolve_validation_thread_params(config, data_config: str, imgsz: int | None = None) -> dict:
    params = build_validation_params(config, data_config, imgsz=imgsz)
    params["batch"] = int(params["batch"])
    params["imgsz"] = int(params["imgsz"])
    params["conf"] = float(params["conf"])
    params["iou"] = float(params["iou"])
    params["plots"] = bool(params["plots"])
    params["save_json"] = bool(params["save_json"])
    params["workers"] = int(_get_config_value(config, "validation.workers", "training.workers", default=0))
    return params


def resolve_validation_device(configured_device, torch_module) -> str:
    device_text = str(configured_device or "auto").strip()
    if device_text.lower() == "auto":
        return "cuda:0" if torch_module.cuda.is_available() else "cpu"
    if device_text.lower() == "cuda":
        return "cuda:0"
    return device_text


def _build_runtime_validation_payload(
    metrics: dict,
    *,
    task_type: str,
    family: str,
    version: str,
    model_loader: str,
) -> dict:
    normalized_task = str(task_type or "").strip().lower() or "detect"
    payload = {
        **dict(metrics or {}),
        "task_type": normalized_task,
        "task_label": task_type_to_label(normalized_task),
        "family": family,
        "version": version,
        "primary_metric_label": _runtime_primary_metric_label(normalized_task),
        "model_loader": model_loader,
    }
    payload["display_metrics"] = build_validation_metric_cards(payload, normalized_task)
    return payload


def _attach_modern_validation_metadata(payload: dict, metrics, model) -> dict:
    """Attach runtime evidence exposed by the Ultralytics validator."""
    save_dir = getattr(metrics, "save_dir", None)
    if not save_dir:
        save_dir = getattr(getattr(model, "validator", None), "save_dir", None)
    if save_dir:
        payload["validation_save_dir"] = str(Path(save_dir).expanduser().resolve())
    return payload


class _ValidateThread(QThread):
    progress_changed = Signal(int, str)
    result_ready = Signal(dict)
    cancelled = Signal()
    error_occurred = Signal(str)

    def __init__(
        self,
        model_path: str,
        data_config: str,
        imgsz: int | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self.model_path = model_path
        self.data_config = data_config
        self.validation_params = resolve_validation_thread_params(self._config, data_config, imgsz=imgsz)
        self.imgsz = self.validation_params["imgsz"]
        self.batch = self.validation_params["batch"]
        self.device = self.validation_params["device"]
        self.conf = self.validation_params["conf"]
        self.iou = self.validation_params["iou"]
        self.plots = self.validation_params["plots"]
        self.save_json = self.validation_params["save_json"]
        self.workers = self.validation_params["workers"]
        self._stop_event = threading.Event()

    def request_stop(self) -> None:
        self._stop_event.set()
        self.requestInterruption()

    def _cancellation_requested(self) -> bool:
        return self._stop_event.is_set() or self.isInterruptionRequested()

    def _raise_if_cancelled(self, *_args) -> None:
        if self._cancellation_requested():
            raise _ValidationCancelled

    def _model_validation_kwargs(self, device: str) -> dict:
        kwargs = dict(self.validation_params)
        kwargs["device"] = device
        kwargs["verbose"] = False
        return kwargs

    def run(self) -> None:
        try:
            self._raise_if_cancelled()
            self.progress_changed.emit(10, "加载模型运行环境...")
            import torch

            self.progress_changed.emit(30, "加载模型权重...")
            family = infer_model_family(self.model_path)
            task_type = infer_model_task_type(self.model_path)
            if family in LEGACY_YOLO_FAMILIES:
                runtime = discover_legacy_runtime(family, config=self._config)
                if not runtime.can_val:
                    raise RuntimeError(runtime.describe())
                if not legacy_task_bridge_ready(
                    family,
                    task_type=task_type,
                    runtime=runtime,
                    model_path=self.model_path,
                ):
                    raise RuntimeError(
                        build_legacy_bridge_reason(
                            runtime,
                            task_type=task_type,
                            model_path=self.model_path,
                        )
                    )
                self.progress_changed.emit(
                    50,
                    f"执行{runtime.display_name}{task_type_to_label(task_type)}验证（可能需要几分钟）...",
                )
                result = run_legacy_validation(
                    runtime,
                    weights=self.model_path,
                    data=self.data_config,
                    imgsz=self.imgsz,
                    batch=self.batch,
                    device=resolve_validation_device(self.device, torch),
                    workers=self.workers,
                    on_line=lambda line: logger.info("[legacy-val] %s", line),
                    stop_check=self._cancellation_requested,
                )
                self._raise_if_cancelled()
                payload = _build_runtime_validation_payload(
                    result.metrics,
                    task_type=task_type,
                    family=family,
                    version=runtime.display_name,
                    model_loader="LegacyRuntimeBridge",
                )
                self.progress_changed.emit(100, "完成")
                self.result_ready.emit(payload)
                return
            if family in EXTERNAL_YOLO_FAMILIES:
                runtime = discover_ecosystem_runtime(family, config=self._config)
                if not runtime.can_val:
                    raise RuntimeError(runtime.describe())
                if task_type != "detect":
                    raise RuntimeError(
                        f"{runtime.display_name} 外部生态当前仅接入 detect 验证桥接，"
                        f"暂不支持 {task_type} 任务。"
                    )
                self.progress_changed.emit(
                    50,
                    f"执行{runtime.display_name}外部生态目标检测验证（可能需要几分钟）...",
                )
                result = run_ecosystem_validation(
                    runtime,
                    weights=self.model_path,
                    data=self.data_config,
                    imgsz=self.imgsz,
                    batch=self.batch,
                    device=resolve_validation_device(self.device, torch),
                    on_line=lambda line: logger.info("[ecosystem-val] %s", line),
                    stop_check=self._cancellation_requested,
                )
                self._raise_if_cancelled()
                payload = _build_runtime_validation_payload(
                    result.metrics,
                    task_type="detect",
                    family=family,
                    version=runtime.display_name,
                    model_loader="EcosystemRuntimeBridge",
                )
                self.progress_changed.emit(100, "完成")
                self.result_ready.emit(payload)
                return

            model, profile = load_yolo_family_model(self.model_path)
            self._raise_if_cancelled()
            if not profile.supports_val:
                raise RuntimeError(
                    f"当前模型家族 {profile.version}（{profile.task_label}）暂不支持统一验证入口"
                )
            device = resolve_validation_device(self.device, torch)

            self.progress_changed.emit(
                50,
                f"执行{profile.task_label}验证（{profile.version}，可能需要几分钟）...",
            )
            add_callback = getattr(model, "add_callback", None)
            if callable(add_callback):
                for event_name in (
                    "on_val_start",
                    "on_val_batch_start",
                    "on_val_batch_end",
                ):
                    add_callback(event_name, self._raise_if_cancelled)
            metrics = model.val(**self._model_validation_kwargs(device))
            self._raise_if_cancelled()

            self.progress_changed.emit(90, "整理验证结果...")
            result = extract_validation_metrics(
                metrics,
                task_type=profile.task_type,
                family=profile.family,
                version=profile.version,
            )
            result["model_loader"] = profile.loader_name
            _attach_modern_validation_metadata(result, metrics, model)
            self.progress_changed.emit(100, "完成")
            self.result_ready.emit(result)
        except _ValidationCancelled:
            self.cancelled.emit()
        except Exception as exc:
            if self._cancellation_requested():
                self.cancelled.emit()
                return
            logger.error("ValidateThread 错误: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))


class _MisDetectExportThread(QThread):
    """
    遍历验证集图片，对每张图运行推理并与 GT 对比。

    满足“漏检”条件（max_iou < 阈值）的原图会复制到 ``output_dir``，
    同时复制对应的 ``.txt`` 标注文件，方便后续复核或再标注。
    """

    progress_changed = Signal(int, int, str)
    log_line = Signal(str)
    finished_ok = Signal(str, int)
    partial_result = Signal(str, int, int, str)
    stopped = Signal(str, int)
    error_occurred = Signal(str)

    def __init__(
        self,
        model_path: str,
        data_config: str,
        output_dir: str,
        iou_threshold: float | None = None,
        conf_threshold: float | None = None,
        max_export: int | None = None,
        parent=None,
        *,
        runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
    ) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._runtime_factory = runtime_factory
        self._model_path = model_path
        self._data_config = data_config
        self._output_dir = output_dir
        self._iou_thresh = float(
            iou_threshold
            if iou_threshold is not None
            else _get_config_value(self._config, "validation.hard_example_export.iou_threshold")
        )
        self._conf_thresh = float(
            conf_threshold
            if conf_threshold is not None
            else _get_config_value(self._config, "validation.hard_example_export.conf_threshold")
        )
        self._max_export = int(
            max_export
            if max_export is not None
            else _get_config_value(self._config, "validation.hard_example_export.max_export")
        )
        self._imgsz = int(_get_config_value(self._config, "validation.imgsz", "training.imgsz"))
        self._report_filename = str(
            _get_config_value(
                self._config,
                "validation.hard_example_export.report_filename",
            )
        )
        self._max_failure_records = int(
            _get_config_value(
                self._config,
                "validation.hard_example_export.max_failure_records",
            )
        )

    def _write_report(
        self,
        output_dir: Path,
        *,
        total: int,
        processed: int,
        exported: int,
        failure_count: int,
        failures: list[dict[str, str]],
    ) -> Path:
        report_path = output_dir / self._report_filename
        payload = {
            "status": "partial" if failure_count else "completed",
            "total_images": total,
            "processed_images": processed,
            "exported_images": exported,
            "failed_images": failure_count,
            "omitted_failure_records": max(failure_count - len(failures), 0),
            "failures": failures,
        }
        content = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        if not atomic_write(report_path, content, encoding="utf-8"):
            raise RuntimeError(f"无法写入困难样本导出报告：{report_path}")
        return report_path

    def request_stop(self) -> None:
        self.requestInterruption()

    @staticmethod
    def _load_gt_boxes(label_path: Path):
        """读取 YOLO 格式 GT 框，返回 ``[[cls, x, y, w, h], ...]``。"""
        if not label_path.exists():
            return []
        boxes = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 5:
                try:
                    boxes.append([int(parts[0])] + [float(x) for x in parts[1:5]])
                except ValueError:
                    pass
        return boxes

    @staticmethod
    def _iou_xywh(a, b):
        """计算两个 YOLO ``[x_c, y_c, w, h]`` 归一化框的 IoU。"""

        def to_xyxy(box):
            x, y, w, h = box
            return x - w / 2, y - h / 2, x + w / 2, y + h / 2

        ax1, ay1, ax2, ay2 = to_xyxy(a[1:])
        bx1, by1, bx2, by2 = to_xyxy(b[1:])
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
        return inter / union if union > 0 else 0.0

    def _is_miss(self, gt_boxes, pred_boxes) -> bool:
        if not gt_boxes:
            return False
        if not pred_boxes:
            return True
        for gt in gt_boxes:
            best_iou = (
                max(self._iou_xywh(gt, pred) for pred in pred_boxes if pred[0] == gt[0])
                if any(pred[0] == gt[0] for pred in pred_boxes)
                else 0.0
            )
            if best_iou < self._iou_thresh:
                return True
        return False

    def run(self) -> None:
        runtime = None
        try:
            import torch

            self.log_line.emit("解析 data.yaml ...")
            samples = resolve_validation_image_samples(self._data_config)
            labeled_count = sum(sample.label_path.is_file() for sample in samples)
            self.log_line.emit(
                f"验证图片：{len(samples)} 张 | 有效标注：{labeled_count} 张"
            )

            out = Path(self._output_dir)
            out_img = out / "images"
            out_lbl = out / "labels"
            out_img.mkdir(parents=True, exist_ok=True)
            out_lbl.mkdir(parents=True, exist_ok=True)
            if self.isInterruptionRequested():
                self.log_line.emit("导出已按用户请求停止")
                self.stopped.emit(str(out), 0)
                return

            self.log_line.emit("加载模型...")
            family = infer_model_family(self._model_path)
            if family in LEGACY_YOLO_FAMILIES or family in EXTERNAL_YOLO_FAMILIES:
                raise RuntimeError(
                    "漏检导出要求模型返回 Ultralytics Results.boxes，当前模型需使用对应生态的专用难例导出桥。"
                )
            device = resolve_validation_device(
                _get_config_value(self._config, "validation.device", "prediction.device"),
                torch,
            )
            runtime = load_raw_inference_runtime(
                self._model_path,
                self._config,
                device=device,
                runtime_factory=self._runtime_factory,
            )
            model = runtime

            exported = 0
            total = len(samples)
            processed = 0
            failure_count = 0
            failures: list[dict[str, str]] = []
            for idx, sample in enumerate(samples):
                if self.isInterruptionRequested():
                    self.log_line.emit(f"导出已停止，已保留 {exported} 个样本")
                    self.stopped.emit(str(out), exported)
                    return
                img_path = sample.image_path
                lbl_path = sample.label_path
                self.progress_changed.emit(idx + 1, total, img_path.name)
                gt_boxes = self._load_gt_boxes(lbl_path)

                try:
                    results = model.predict(
                        source=str(img_path),
                        conf=self._conf_thresh,
                        imgsz=self._imgsz,
                        device=device,
                        verbose=False,
                    )
                    result = results[0]
                    boxes_xyxy = result.boxes.xyxy.cpu().numpy() if result.boxes else []
                    cls_ids = (
                        result.boxes.cls.cpu().numpy().astype(int) if result.boxes else []
                    )
                    img_w, img_h = result.orig_shape[1], result.orig_shape[0]
                    pred_boxes = []
                    for i, box in enumerate(boxes_xyxy):
                        x1, y1, x2, y2 = box
                        xc = ((x1 + x2) / 2) / img_w
                        yc = ((y1 + y2) / 2) / img_h
                        w = (x2 - x1) / img_w
                        h = (y2 - y1) / img_h
                        pred_boxes.append([int(cls_ids[i]), xc, yc, w, h])
                except Exception as exc:
                    failure_count += 1
                    if len(failures) < self._max_failure_records:
                        failures.append(
                            {"image": str(img_path), "error": str(exc)}
                        )
                    self.log_line.emit(f"  [WARN] 推理失败 {img_path.name}: {exc}")
                    continue

                processed += 1

                if self._is_miss(gt_boxes, pred_boxes):
                    target_image = out_img / sample.output_relative_path
                    target_label = out_lbl / sample.output_relative_path.with_suffix(".txt")
                    target_image.parent.mkdir(parents=True, exist_ok=True)
                    target_label.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(img_path, target_image)
                    if lbl_path.exists():
                        shutil.copy2(lbl_path, target_label)
                    exported += 1
                    self.log_line.emit(f"  已导出漏检样本: {img_path.name}")
                    if self._max_export > 0 and exported >= self._max_export:
                        self.log_line.emit(f"  已达到最大导出数量 {self._max_export}，提前终止")
                        break

            report_path = self._write_report(
                out,
                total=total,
                processed=processed,
                exported=exported,
                failure_count=failure_count,
                failures=failures,
            )
            if failure_count:
                self.log_line.emit(
                    f"导出部分完成：成功处理={processed}，推理失败={failure_count}，"
                    f"漏检导出={exported}，报告={report_path}"
                )
                self.partial_result.emit(
                    str(out), exported, failure_count, str(report_path)
                )
                return

            self.log_line.emit(
                f"\n导出完成：总图={total}，漏检导出={exported}，目录={str(out)}"
            )
            self.finished_ok.emit(str(out), exported)
        except Exception as exc:
            logger.error("MisDetectExportThread 错误: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))
        finally:
            if runtime is not None:
                runtime.release()


__all__ = ["_MisDetectExportThread", "_ValidateThread"]
