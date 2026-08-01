import os
from pathlib import Path
import shutil

import pytest
import torch

from yolov8.core.knowledge_distillation import (
    DistillationConfig,
    KnowledgeDistillationTrainer,
)


pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.real_training,
]


def test_real_cpu_distillation_trains_saves_and_reports_teacher_losses(tmp_path):
    cuda_state_before = (
        os.environ.get("CUDA_VISIBLE_DEVICES"),
        torch.cuda.is_available(),
        torch.cuda.device_count(),
    )
    source_dataset = Path(__file__).resolve().parents[2] / "data" / "legacy_smoke"
    dataset = tmp_path / "dataset"
    shutil.copytree(source_dataset, dataset)
    for cache_path in dataset.glob("labels/*.cache*"):
        cache_path.unlink()

    trainer = KnowledgeDistillationTrainer(
        teacher_model_path="yolov8s.yaml",
        student_model_path="yolov8n.yaml",
        config=DistillationConfig(
            temperature=2.0,
            alpha=0.5,
            beta=0.5,
            feature_matching=True,
        ),
    )
    result = trainer.train_with_distillation(
        data_config=str(dataset / "data.yaml"),
        epochs=1,
        batch_size=2,
        learning_rate=0.001,
        save_dir=str(tmp_path / "distillation"),
        device="cpu",
        imgsz=64,
        workers=0,
        plots=False,
        cache=False,
        verbose=False,
    )

    assert result["success"] is True
    assert Path(result["model_path"]).is_file()
    summary = result["distillation"]
    assert summary["applied"] is True
    assert summary["batches"] == 1
    assert summary["feature_matching"] is True
    assert set(summary["average_components"]) == {"class", "box", "feature"}
    assert all(value > 0 for value in summary["average_components"].values())
    assert (
        os.environ.get("CUDA_VISIBLE_DEVICES"),
        torch.cuda.is_available(),
        torch.cuda.device_count(),
    ) == cuda_state_before
