from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from yolov8.core.distillation_runtime import (
    DetectionDistillationSettings,
    compute_detection_distillation_loss,
)
from yolov8.core.knowledge_distillation import (
    DistillationConfig,
    KnowledgeDistillationTrainer,
)


def _detection_output(*, requires_grad: bool):
    return {
        "boxes": torch.randn(2, 64, 21, requires_grad=requires_grad),
        "scores": torch.randn(2, 3, 21, requires_grad=requires_grad),
        "feats": [
            torch.randn(2, 8, 4, 4, requires_grad=requires_grad),
            torch.randn(2, 16, 2, 2, requires_grad=requires_grad),
        ],
    }


def test_detection_distillation_loss_guides_student_without_teacher_gradients():
    student = _detection_output(requires_grad=True)
    teacher = _detection_output(requires_grad=True)
    settings = DetectionDistillationSettings(
        temperature=2.0,
        alpha=0.6,
        beta=0.4,
        feature_matching=True,
    )

    loss, components = compute_detection_distillation_loss(student, teacher, settings)
    loss.backward()

    assert set(components) == {"class", "box", "feature"}
    assert float(loss.detach()) > 0
    assert student["scores"].grad is not None
    assert student["boxes"].grad is not None
    assert all(feature.grad is not None for feature in student["feats"])
    assert teacher["scores"].grad is None
    assert teacher["boxes"].grad is None
    assert all(feature.grad is None for feature in teacher["feats"])


@pytest.mark.parametrize(
    "kwargs",
    (
        {"temperature": 0, "alpha": 0.5, "beta": 0.5},
        {"temperature": 2, "alpha": -0.1, "beta": 1.1},
        {"temperature": 2, "alpha": 0.7, "beta": 0.4},
    ),
)
def test_distillation_config_rejects_invalid_loss_weights(kwargs):
    with pytest.raises(ValueError):
        DistillationConfig(**kwargs)


def test_train_with_distillation_reports_validation_metrics_and_runtime_summary(
    tmp_path,
):
    validation_metrics = {
        "metrics/mAP50(B)": 0.72,
        "metrics/mAP50-95(B)": 0.51,
        "metrics/precision(B)": 0.8,
        "metrics/recall(B)": 0.63,
    }
    captured = {}

    class _Student:
        model_path = "student.pt"

        def train(self, **kwargs):
            captured.update(kwargs)
            model = SimpleNamespace(
                distillation_summary=lambda: {
                    "applied": True,
                    "batches": 4,
                    "average_loss": 0.25,
                }
            )
            self.trainer = SimpleNamespace(
                model=model,
                best=Path(tmp_path) / "best.pt",
                last=Path(tmp_path) / "last.pt",
            )
            return SimpleNamespace(results_dict=validation_metrics)

        def val(self, **_kwargs):
            raise AssertionError("train() already returned final validation metrics")

    trainer = KnowledgeDistillationTrainer.__new__(KnowledgeDistillationTrainer)
    trainer.logger = SimpleNamespace(
        info=lambda *_args, **_kwargs: None, error=lambda *_args, **_kwargs: None
    )
    trainer.config = DistillationConfig()
    trainer.teacher_model_path = "teacher.pt"
    trainer.student_model_path = "student.pt"
    trainer.teacher_model = SimpleNamespace(model=object(), model_path="teacher.pt")
    trainer.student_model = _Student()
    trainer._total_distillations = 0
    trainer._total_training_time = 0.0
    trainer._best_student_metrics = {}

    result = trainer.train_with_distillation(
        data_config="dataset.yaml",
        epochs=1,
        batch_size=2,
        learning_rate=0.001,
        save_dir=str(tmp_path),
        device="cpu",
    )

    assert result["success"] is True
    assert result["best_metrics"]["map50"] == pytest.approx(0.72)
    assert result["distillation"]["applied"] is True
    assert result["model_path"] == str(Path(tmp_path) / "best.pt")
    assert captured["trainer"] is not None
    assert captured["device"] == torch.device("cpu")
