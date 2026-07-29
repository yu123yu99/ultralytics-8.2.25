"""Ultralytics detection trainer integration for real teacher-student distillation."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
import uuid
import weakref

import torch
import torch.nn.functional as F
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel


_TEACHER_MODELS: weakref.WeakValueDictionary[str, DetectionModel] = (
    weakref.WeakValueDictionary()
)


@dataclass(frozen=True)
class DetectionDistillationSettings:
    temperature: float
    alpha: float
    beta: float
    feature_matching: bool

    def __post_init__(self) -> None:
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be a finite value greater than zero")
        if not math.isfinite(self.alpha) or not 0 <= self.alpha <= 1:
            raise ValueError("alpha must be between zero and one")
        if not math.isfinite(self.beta) or not 0 <= self.beta <= 1:
            raise ValueError("beta must be between zero and one")
        if not math.isclose(self.alpha + self.beta, 1.0):
            raise ValueError("alpha and beta must sum to one")


def _parsed_detection_output(output) -> dict[str, torch.Tensor]:
    parsed = output[1] if isinstance(output, tuple) else output
    if not isinstance(parsed, dict):
        raise TypeError("detection distillation requires dictionary model outputs")
    missing = {"boxes", "scores"}.difference(parsed)
    if missing:
        raise ValueError(
            "detection output is missing required tensors: "
            + ", ".join(sorted(missing))
        )
    return parsed


def _feature_attention(feature: torch.Tensor) -> torch.Tensor:
    if feature.ndim < 3:
        raise ValueError("feature distillation requires spatial feature tensors")
    attention = feature.float().pow(2).mean(dim=1, keepdim=True)
    flat = attention.flatten(1)
    norm = flat.norm(p=2, dim=1, keepdim=True).clamp_min(torch.finfo(flat.dtype).eps)
    return (flat / norm).reshape_as(attention)


def compute_detection_distillation_loss(
    student_output,
    teacher_output,
    settings: DetectionDistillationSettings,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute normalized output and optional multi-scale feature distillation losses."""
    student = _parsed_detection_output(student_output)
    teacher = _parsed_detection_output(teacher_output)
    student_scores = student["scores"]
    teacher_scores = teacher["scores"].detach()
    student_boxes = student["boxes"]
    teacher_boxes = teacher["boxes"].detach()

    if student_scores.shape != teacher_scores.shape:
        raise ValueError(
            "teacher and student class outputs are incompatible: "
            f"{tuple(teacher_scores.shape)} != {tuple(student_scores.shape)}"
        )
    if student_boxes.shape != teacher_boxes.shape:
        raise ValueError(
            "teacher and student box outputs are incompatible: "
            f"{tuple(teacher_boxes.shape)} != {tuple(student_boxes.shape)}"
        )

    temperature = settings.temperature
    class_loss = F.kl_div(
        F.log_softmax(student_scores / temperature, dim=1),
        F.softmax(teacher_scores / temperature, dim=1),
        reduction="none",
    ).sum(dim=1).mean() * (temperature**2)
    box_loss = F.smooth_l1_loss(student_boxes, teacher_boxes)
    components = {"class": class_loss, "box": box_loss}

    if settings.feature_matching:
        student_features = tuple(student.get("feats") or ())
        teacher_features = tuple(teacher.get("feats") or ())
        if not student_features or len(student_features) != len(teacher_features):
            raise ValueError(
                "teacher and student multi-scale features are incompatible"
            )
        feature_losses = []
        for student_feature, teacher_feature in zip(
            student_features,
            teacher_features,
            strict=True,
        ):
            if (
                student_feature.shape[0] != teacher_feature.shape[0]
                or student_feature.shape[2:] != teacher_feature.shape[2:]
            ):
                raise ValueError(
                    "teacher and student feature map geometry is incompatible"
                )
            feature_losses.append(
                F.mse_loss(
                    _feature_attention(student_feature),
                    _feature_attention(teacher_feature.detach()),
                )
            )
        components["feature"] = torch.stack(feature_losses).mean()

    return torch.stack(tuple(components.values())).mean(), components


class DistillationDetectionModel(DetectionModel):
    """Detection model that augments the normal supervised loss with teacher guidance."""

    def __init__(
        self,
        cfg,
        *,
        nc: int,
        ch: int,
        teacher_model: DetectionModel,
        settings: DetectionDistillationSettings,
        verbose: bool = True,
    ) -> None:
        super().__init__(cfg, nc=nc, ch=ch, verbose=verbose)
        teacher_key = uuid.uuid4().hex
        _TEACHER_MODELS[teacher_key] = teacher_model
        self._distillation_teacher_key = teacher_key
        self._distillation_settings = settings
        self._distillation_batches = 0
        self._distillation_loss_total = 0.0
        self._distillation_component_totals: dict[str, float] = {}

    def loss(self, batch, preds=None):
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        if preds is None:
            preds = self.forward(batch["img"])
        hard_loss, hard_items = self.criterion(preds, batch)

        teacher_model = _TEACHER_MODELS.get(self._distillation_teacher_key)
        if teacher_model is None:
            raise RuntimeError("teacher model was released during distillation")
        teacher_model.eval()
        with torch.no_grad():
            teacher_output = teacher_model(batch["img"])
        distillation_loss, components = compute_detection_distillation_loss(
            preds,
            teacher_output,
            self._distillation_settings,
        )

        batch_size = int(batch["img"].shape[0])
        combined_loss = hard_loss * self._distillation_settings.beta
        combined_loss = combined_loss.clone()
        combined_loss[1] += (
            self._distillation_settings.alpha * distillation_loss * batch_size
        )
        combined_items = hard_items * self._distillation_settings.beta
        combined_items = combined_items.clone()
        combined_items[1] += (
            self._distillation_settings.alpha * distillation_loss.detach()
        )

        self._distillation_batches += 1
        self._distillation_loss_total += float(distillation_loss.detach().cpu())
        for name, value in components.items():
            self._distillation_component_totals[name] = (
                self._distillation_component_totals.get(name, 0.0)
                + float(value.detach().cpu())
            )
        return combined_loss, combined_items

    def distillation_summary(self) -> dict[str, object]:
        count = self._distillation_batches
        divisor = max(count, 1)
        return {
            "applied": count > 0,
            "batches": count,
            "average_loss": self._distillation_loss_total / divisor,
            "average_components": {
                name: total / divisor
                for name, total in self._distillation_component_totals.items()
            },
            "feature_matching": self._distillation_settings.feature_matching,
        }


class DistillationDetectionTrainer(DetectionTrainer):
    """Ultralytics trainer that constructs a distillation-aware detection model."""

    def __init__(
        self,
        *args,
        teacher_model: DetectionModel,
        distillation_settings: DetectionDistillationSettings,
        **kwargs,
    ) -> None:
        self._teacher_model = teacher_model
        self._distillation_settings = distillation_settings
        super().__init__(*args, **kwargs)

    def get_model(self, cfg=None, weights=None, verbose=True):
        self._teacher_model.to(self.device)
        self._teacher_model.eval()
        for parameter in self._teacher_model.parameters():
            parameter.requires_grad = False
        model = DistillationDetectionModel(
            cfg,
            nc=self.data["nc"],
            ch=self.data["channels"],
            teacher_model=self._teacher_model,
            settings=self._distillation_settings,
            verbose=verbose,
        )
        if weights:
            model.load(weights)
        return model


def make_distillation_trainer(
    teacher_model: DetectionModel,
    settings: DetectionDistillationSettings,
):
    return partial(
        DistillationDetectionTrainer,
        teacher_model=teacher_model,
        distillation_settings=settings,
    )


__all__ = [
    "DetectionDistillationSettings",
    "DistillationDetectionModel",
    "DistillationDetectionTrainer",
    "compute_detection_distillation_loss",
    "make_distillation_trainer",
]
