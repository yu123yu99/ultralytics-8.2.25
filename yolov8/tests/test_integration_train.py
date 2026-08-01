#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""训练流程集成测试。"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.real_training,
]

# 添加项目路径
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


def _copy_fixture_dataset(target_root: Path) -> Path:
    """构造最小可训练数据集。"""
    fixture_root = project_root / "yolov8" / "tests" / "fixtures"
    images_root = fixture_root / "images"
    labels_root = fixture_root / "labels"

    for split in ("train", "val"):
        (target_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (target_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    image_names = ["test_image_1.jpg", "test_image_2.jpg"]
    label_names = ["test_image_1.txt", "test_image_2.txt"]
    split_names = ["train", "val"]

    for image_name, label_name, split in zip(
        image_names,
        label_names,
        split_names,
        strict=True,
    ):
        shutil.copy2(images_root / image_name, target_root / "images" / split / image_name)
        shutil.copy2(labels_root / label_name, target_root / "labels" / split / label_name)

    data_yaml = target_root / "test.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {target_root.as_posix()}",
                "train: images/train",
                "val: images/val",
                "nc: 2",
                "names: ['class1', 'class2']",
            ]
        ),
        encoding="utf-8",
    )
    return data_yaml


def _resolve_training_model() -> str:
    candidate_paths = [
        project_root / "yolov8" / "weights" / "yolov8n.pt",
        project_root / "weights" / "yolov8n.pt",
        project_root / "assets" / "weights" / "yolov8n.pt",
    ]
    for candidate in candidate_paths:
        if candidate.exists():
            return str(candidate)
    return "yolov8n.yaml"


@pytest.fixture
def temp_workspace(tmp_path):
    workspace = tmp_path / "test_workspace"
    workspace.mkdir()
    (workspace / "data").mkdir()
    (workspace / "runs").mkdir()
    (workspace / "model").mkdir()
    yield workspace
    if workspace.exists():
        shutil.rmtree(workspace)


@pytest.fixture
def minimal_dataset(temp_workspace):
    return _copy_fixture_dataset(temp_workspace / "data")


class TestTrainingIntegration:
    """训练流程集成测试。"""

    @pytest.mark.integration
    @pytest.mark.slow
    def test_train_workflow_minimal(self, temp_workspace, minimal_dataset):
        from yolov8.core.unified_yolo import train

        result = train(
            model=_resolve_training_model(),
            data=str(minimal_dataset),
            epochs=1,
            imgsz=64,
            batch=1,
            workers=0,
            device="cpu",
            project=str(temp_workspace / "runs"),
            name="integration_train",
            exist_ok=True,
            verbose=False,
            save=False,
            plots=False,
        )

        assert result is not None
        weights_dir = temp_workspace / "runs" / "integration_train" / "weights"
        assert weights_dir.exists()
        assert (weights_dir / "best.pt").exists()

    @pytest.mark.integration
    def test_config_loading(self):
        from yolov8.utils.config import ConfigManager

        config = ConfigManager()
        assert config is not None
        model_type = config.get("model.type", default="yolov8n.pt")
        assert model_type is not None

    @pytest.mark.integration
    def test_model_loading_workflow(self):
        from yolov8.core.unified_yolo import _guess_version_from_name, load_model

        version = _guess_version_from_name("yolov8n.pt", None)
        assert version == "v8"

        model = load_model(model=_resolve_training_model(), task="detect", verbose=False)
        assert model is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-m", "integration"])
