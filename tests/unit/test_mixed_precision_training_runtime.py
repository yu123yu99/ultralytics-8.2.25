from __future__ import annotations

import pytest
import torch

from yolov8.core.mixed_precision_training import (
    MixedPrecisionTrainer,
    create_mixed_precision_trainer,
    train_with_amp,
)


def _model_and_optimizer():
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    return model, optimizer


def test_factory_accepts_nested_mapping_configuration() -> None:
    model, optimizer = _model_and_optimizer()

    trainer = create_mixed_precision_trainer(
        model,
        optimizer,
        {
            "training": {
                "mixed_precision": {
                    "enabled": False,
                    "init_scale": 128.0,
                    "growth_interval": 4,
                }
            }
        },
    )

    assert isinstance(trainer, MixedPrecisionTrainer)
    assert trainer.enabled is False
    assert trainer.scaler is None


def test_cpu_training_runs_real_forward_backward_and_updates_weights() -> None:
    torch.manual_seed(7)
    model, optimizer = _model_and_optimizer()
    before = model.weight.detach().clone()
    batches = [
        {
            "image": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            "label": torch.tensor([0, 1]),
        },
        {
            "image": torch.tensor([[1.0, 1.0], [-1.0, 0.0]]),
            "label": torch.tensor([1, 0]),
        },
    ]

    result = train_with_amp(
        model,
        batches,
        optimizer,
        epochs=2,
        device="cpu",
    )

    assert result is model
    assert not torch.equal(model.weight.detach(), before)
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_training_rejects_empty_loader_and_non_positive_epochs() -> None:
    model, optimizer = _model_and_optimizer()

    with pytest.raises(ValueError, match="at least one batch"):
        train_with_amp(model, [], optimizer, epochs=1, device="cpu")

    with pytest.raises(ValueError, match="greater than zero"):
        train_with_amp(model, [], optimizer, epochs=0, device="cpu")
