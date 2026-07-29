"""Deterministic eager fallbacks for legacy ONNX and TensorRT NMS exports."""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn as nn

from yolov8.models.experimental_config import ExperimentalModelSettings


def _number(
    value: Any,
    name: str,
    *,
    minimum: float,
    maximum: Optional[float] = None,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(normalized) or normalized < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    if maximum is not None and normalized > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return normalized


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _scalar(value: Any, name: str) -> float:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} must contain one value")
        return float(value.detach().cpu().item())
    return float(value)


def _positive_scalar_integer(value: Any, name: str) -> int:
    normalized = _scalar(value, name)
    if (
        not math.isfinite(normalized)
        or normalized <= 0
        or not normalized.is_integer()
    ):
        raise ValueError(f"{name} must be a positive integer")
    return int(normalized)


def _validate_nms_inputs(
    boxes: torch.Tensor,
    scores: torch.Tensor,
) -> None:
    if boxes.ndim != 3 or boxes.shape[-1] != 4:
        raise ValueError("boxes must have shape [batch, boxes, 4]")
    if scores.ndim != 3:
        raise ValueError("scores must be a 3D tensor")
    if scores.shape[0] != boxes.shape[0] or scores.shape[-1] != boxes.shape[1]:
        raise ValueError("scores and boxes dimensions are incompatible")


def _box_iou(reference: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    top_left = torch.maximum(reference[:2], candidates[:, :2])
    bottom_right = torch.minimum(reference[2:], candidates[:, 2:])
    intersection = (bottom_right - top_left).clamp(min=0).prod(dim=1)
    reference_area = (reference[2:] - reference[:2]).clamp(min=0).prod()
    candidate_area = (
        (candidates[:, 2:] - candidates[:, :2]).clamp(min=0).prod(dim=1)
    )
    union = reference_area + candidate_area - intersection
    return intersection / union.clamp(min=torch.finfo(boxes_dtype(reference)).eps)


def boxes_dtype(tensor: torch.Tensor) -> torch.dtype:
    return tensor.dtype if tensor.is_floating_point() else torch.float32


def _nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    iou_threshold: float,
    max_output: int,
) -> torch.Tensor:
    order = torch.argsort(scores, descending=True)
    selected: list[torch.Tensor] = []
    while order.numel() and len(selected) < max_output:
        current = order[0]
        selected.append(current)
        if order.numel() == 1:
            break
        remaining = order[1:]
        keep = _box_iou(boxes[current], boxes[remaining]) <= iou_threshold
        order = remaining[keep]
    if not selected:
        return torch.empty(0, dtype=torch.long, device=boxes.device)
    return torch.stack(selected).to(dtype=torch.long)


def _selected_indices(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    max_output: int,
    iou_threshold: float,
    score_threshold: float,
) -> torch.Tensor:
    _validate_nms_inputs(boxes, scores)
    rows: list[torch.Tensor] = []
    for batch_index in range(boxes.shape[0]):
        for class_index in range(scores.shape[1]):
            class_scores = scores[batch_index, class_index]
            candidates = torch.nonzero(
                class_scores >= score_threshold,
                as_tuple=False,
            ).flatten()
            if candidates.numel() == 0:
                continue
            kept_local = _nms(
                boxes[batch_index, candidates],
                class_scores[candidates],
                iou_threshold,
                max_output,
            )
            kept = candidates[kept_local]
            batch_column = torch.full_like(kept, batch_index)
            class_column = torch.full_like(kept, class_index)
            rows.append(torch.stack((batch_column, class_column, kept), dim=1))
    if not rows:
        return torch.empty((0, 3), dtype=torch.int64, device=boxes.device)
    return torch.cat(rows, dim=0).to(dtype=torch.int64)


class ORT_NMS(torch.autograd.Function):
    """ONNX Runtime NonMaxSuppression with a deterministic eager fallback."""

    @staticmethod
    def forward(
        ctx,
        boxes,
        scores,
        max_output_boxes_per_class,
        iou_threshold,
        score_threshold,
    ):
        del ctx
        return _selected_indices(
            boxes,
            scores,
            _positive_scalar_integer(
                max_output_boxes_per_class,
                "max output",
            ),
            _number(
                _scalar(iou_threshold, "iou threshold"),
                "iou threshold",
                minimum=0.0,
                maximum=1.0,
            ),
            _number(
                _scalar(score_threshold, "score threshold"),
                "score threshold",
                minimum=0.0,
                maximum=1.0,
            ),
        )

    @staticmethod
    def symbolic(
        graph,
        boxes,
        scores,
        max_output_boxes_per_class,
        iou_threshold,
        score_threshold,
    ):
        return graph.op(
            "NonMaxSuppression",
            boxes,
            scores,
            max_output_boxes_per_class,
            iou_threshold,
            score_threshold,
        )


def _xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    center = boxes[..., :2]
    half_size = boxes[..., 2:].clamp(min=0) / 2
    return torch.cat((center - half_size, center + half_size), dim=-1)


class TRT_NMS(torch.autograd.Function):
    """TensorRT EfficientNMS with device-safe deterministic eager output."""

    @staticmethod
    def forward(
        ctx,
        boxes,
        scores,
        background_class,
        box_coding,
        iou_threshold,
        max_output_boxes,
        plugin_version,
        score_activation,
        score_threshold,
    ):
        del ctx, plugin_version
        if scores.ndim != 3 or scores.shape[:2] != boxes.shape[:2]:
            raise ValueError(
                "TensorRT scores must have shape [batch, boxes, classes]"
            )
        max_output = _positive_scalar_integer(max_output_boxes, "max output")
        iou = _number(
            iou_threshold,
            "iou threshold",
            minimum=0.0,
            maximum=1.0,
        )
        threshold = _number(
            score_threshold,
            "score threshold",
            minimum=0.0,
            maximum=1.0,
        )
        if int(score_activation) not in {0, 1}:
            raise ValueError("score_activation must be 0 or 1")
        normalized_scores = (
            scores.sigmoid() if int(score_activation) == 1 else scores
        )
        normalized_box_coding = int(box_coding)
        if normalized_box_coding not in {0, 1}:
            raise ValueError("box_coding must be 0 or 1")
        normalized_boxes = (
            _xywh_to_xyxy(boxes)
            if normalized_box_coding == 1
            else boxes.clone()
        )
        class_scores = normalized_scores.transpose(1, 2).contiguous()
        background = int(background_class)
        if 0 <= background < class_scores.shape[1]:
            class_scores = class_scores.clone()
            class_scores[:, background] = -torch.inf

        selected = _selected_indices(
            normalized_boxes,
            class_scores,
            max_output,
            iou,
            threshold,
        )
        batch_size = boxes.shape[0]
        num_det = torch.zeros(
            (batch_size, 1),
            dtype=torch.int32,
            device=boxes.device,
        )
        det_boxes = torch.zeros(
            (batch_size, max_output, 4),
            dtype=boxes.dtype,
            device=boxes.device,
        )
        det_scores = torch.zeros(
            (batch_size, max_output),
            dtype=scores.dtype,
            device=scores.device,
        )
        det_classes = torch.full(
            (batch_size, max_output),
            -1,
            dtype=torch.int32,
            device=scores.device,
        )
        for batch_index in range(batch_size):
            batch_rows = selected[selected[:, 0] == batch_index]
            if batch_rows.numel() == 0:
                continue
            row_scores = class_scores[
                batch_index,
                batch_rows[:, 1],
                batch_rows[:, 2],
            ]
            order = torch.argsort(row_scores, descending=True)[:max_output]
            batch_rows = batch_rows[order]
            row_scores = row_scores[order]
            count = batch_rows.shape[0]
            num_det[batch_index, 0] = count
            det_boxes[batch_index, :count] = normalized_boxes[
                batch_index,
                batch_rows[:, 2],
            ]
            det_scores[batch_index, :count] = row_scores
            det_classes[batch_index, :count] = batch_rows[:, 1].to(
                dtype=torch.int32
            )
        return num_det, det_boxes, det_scores, det_classes

    @staticmethod
    def symbolic(
        graph,
        boxes,
        scores,
        background_class,
        box_coding,
        iou_threshold,
        max_output_boxes,
        plugin_version,
        score_activation,
        score_threshold,
    ):
        outputs = graph.op(
            "TRT::EfficientNMS_TRT",
            boxes,
            scores,
            background_class_i=background_class,
            box_coding_i=box_coding,
            iou_threshold_f=iou_threshold,
            max_output_boxes_i=max_output_boxes,
            plugin_version_s=plugin_version,
            score_activation_i=score_activation,
            score_threshold_f=score_threshold,
            outputs=4,
        )
        nums, output_boxes, output_scores, classes = outputs
        return nums, output_boxes, output_scores, classes


class ONNX_ORT(nn.Module):
    """Legacy ONNX Runtime export wrapper with class-aware NMS."""

    def __init__(
        self,
        max_obj: Optional[int] = None,
        iou_thres: Optional[float] = None,
        score_thres: Optional[float] = None,
        max_wh: Optional[float] = None,
        device=None,
        n_classes: Optional[int] = None,
        *,
        config: Any = None,
    ) -> None:
        super().__init__()
        settings = ExperimentalModelSettings.from_config(config)
        max_detections = _positive_integer(
            settings.nms_max_detections if max_obj is None else max_obj,
            "max_obj",
        )
        iou = _number(
            settings.nms_iou_threshold if iou_thres is None else iou_thres,
            "iou_thres",
            minimum=0.0,
            maximum=1.0,
        )
        score = _number(
            settings.nms_score_threshold
            if score_thres is None
            else score_thres,
            "score_thres",
            minimum=0.0,
            maximum=1.0,
        )
        self.max_wh = _number(
            settings.nms_max_wh if max_wh is None else max_wh,
            "max_wh",
            minimum=0.0,
        )
        self.n_classes = _positive_integer(
            settings.default_num_classes if n_classes is None else n_classes,
            "n_classes",
        )
        target_device = torch.device("cpu") if device is None else torch.device(device)
        self.register_buffer(
            "max_obj",
            torch.tensor([max_detections], device=target_device),
        )
        self.register_buffer(
            "iou_threshold",
            torch.tensor([iou], device=target_device),
        )
        self.register_buffer(
            "score_threshold",
            torch.tensor([score], device=target_device),
        )
        self.register_buffer(
            "convert_matrix",
            torch.tensor(
                [
                    [1, 0, 1, 0],
                    [0, 1, 0, 1],
                    [-0.5, 0, 0.5, 0],
                    [0, -0.5, 0, 0.5],
                ],
                dtype=torch.float32,
                device=target_device,
            ),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3 or inputs.shape[-1] < 5:
            raise ValueError(
                "Predictions must have shape [batch, boxes, attributes]"
            )
        boxes = inputs[:, :, :4] @ self.convert_matrix
        confidence = inputs[:, :, 4:5]
        class_logits = inputs[:, :, 5:]
        if self.n_classes == 1:
            scores = confidence
        else:
            if class_logits.shape[-1] < self.n_classes:
                raise ValueError("Prediction class count is smaller than n_classes")
            scores = class_logits[:, :, : self.n_classes] * confidence
        max_score, category_id = scores.max(2, keepdim=True)
        nms_boxes = boxes + category_id.to(boxes.dtype) * self.max_wh
        selected = ORT_NMS.apply(
            nms_boxes,
            max_score.transpose(1, 2).contiguous(),
            self.max_obj,
            self.iou_threshold,
            self.score_threshold,
        )
        batch_indices = selected[:, 0]
        box_indices = selected[:, 2]
        selected_boxes = boxes[batch_indices, box_indices]
        selected_categories = category_id[
            batch_indices,
            box_indices,
        ].to(boxes.dtype)
        selected_scores = max_score[batch_indices, box_indices]
        return torch.cat(
            (
                batch_indices.unsqueeze(1).to(boxes.dtype),
                selected_boxes,
                selected_categories,
                selected_scores,
            ),
            dim=1,
        )


class ONNX_TRT(nn.Module):
    """Legacy TensorRT export wrapper using EfficientNMS."""

    def __init__(
        self,
        max_obj: Optional[int] = None,
        iou_thres: Optional[float] = None,
        score_thres: Optional[float] = None,
        max_wh=None,
        device=None,
        n_classes: Optional[int] = None,
        *,
        config: Any = None,
    ) -> None:
        super().__init__()
        if max_wh is not None:
            raise ValueError("TensorRT NMS requires max_wh=None")
        settings = ExperimentalModelSettings.from_config(config)
        self.max_obj = _positive_integer(
            settings.nms_max_detections if max_obj is None else max_obj,
            "max_obj",
        )
        self.iou_threshold = _number(
            settings.nms_iou_threshold if iou_thres is None else iou_thres,
            "iou_thres",
            minimum=0.0,
            maximum=1.0,
        )
        self.score_threshold = _number(
            settings.nms_score_threshold
            if score_thres is None
            else score_thres,
            "score_thres",
            minimum=0.0,
            maximum=1.0,
        )
        self.n_classes = _positive_integer(
            settings.default_num_classes if n_classes is None else n_classes,
            "n_classes",
        )
        self.background_class = -1
        self.box_coding = 1
        self.plugin_version = "1"
        self.score_activation = 0
        self.device = torch.device("cpu") if device is None else torch.device(device)

    def forward(self, inputs: torch.Tensor):
        if inputs.ndim != 3 or inputs.shape[-1] < 5:
            raise ValueError(
                "Predictions must have shape [batch, boxes, attributes]"
            )
        boxes = inputs[:, :, :4]
        confidence = inputs[:, :, 4:5]
        class_logits = inputs[:, :, 5:]
        if self.n_classes == 1:
            scores = confidence
        else:
            if class_logits.shape[-1] < self.n_classes:
                raise ValueError("Prediction class count is smaller than n_classes")
            scores = class_logits[:, :, : self.n_classes] * confidence
        return TRT_NMS.apply(
            boxes,
            scores,
            self.background_class,
            self.box_coding,
            self.iou_threshold,
            self.max_obj,
            self.plugin_version,
            self.score_activation,
            self.score_threshold,
        )


class End2End(nn.Module):
    """Attach an export-only NMS wrapper to a detector."""

    def __init__(
        self,
        model: nn.Module,
        max_obj: Optional[int] = None,
        iou_thres: Optional[float] = None,
        score_thres: Optional[float] = None,
        max_wh=None,
        device=None,
        n_classes: Optional[int] = None,
        *,
        config: Any = None,
    ) -> None:
        super().__init__()
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch module")
        if isinstance(max_wh, bool) or (
            max_wh is not None and not isinstance(max_wh, (int, float))
        ):
            raise TypeError("max_wh must be numeric or None")
        target_device = torch.device("cpu") if device is None else torch.device(device)
        self.model = model.to(target_device)
        model_layers = getattr(self.model, "model", None)
        if not isinstance(model_layers, (nn.ModuleList, list, tuple)) or not model_layers:
            raise ValueError("model must expose a non-empty model layer sequence")
        model_layers[-1].end2end = True
        wrapper = ONNX_TRT if max_wh is None else ONNX_ORT
        self.end2end = wrapper(
            max_obj,
            iou_thres,
            score_thres,
            max_wh,
            target_device,
            n_classes,
            config=config,
        ).eval()

    def forward(self, inputs: torch.Tensor):
        predictions = self.model(inputs)
        if isinstance(predictions, (tuple, list)):
            if not predictions:
                raise ValueError("model returned an empty prediction sequence")
            predictions = predictions[0]
        if not isinstance(predictions, torch.Tensor):
            raise TypeError("model must return tensor predictions")
        return self.end2end(predictions)


__all__ = [
    "End2End",
    "ONNX_ORT",
    "ONNX_TRT",
    "ORT_NMS",
    "TRT_NMS",
]
