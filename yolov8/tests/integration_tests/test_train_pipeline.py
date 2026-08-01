#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""训练工作流集成测试。"""

from __future__ import annotations

import shutil
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.real_training,
]

# 添加项目根目录
project_root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(project_root))


def _resolve_training_model() -> Path:
    candidate_paths = [
        project_root / "yolov8" / "weights" / "yolov8n.pt",
        project_root / "weights" / "yolov8n.pt",
        project_root / "assets" / "weights" / "yolov8n.pt",
    ]
    for candidate in candidate_paths:
        if candidate.exists():
            return candidate
    return Path("yolov8n.yaml")


class TestTrainingPipeline(unittest.TestCase):
    """训练流程集成测试。"""

    @classmethod
    def setUpClass(cls):
        cls.temp_dir = Path(tempfile.mkdtemp(prefix="workflow_train_"))
        cls.test_data_dir = cls.temp_dir / "data"
        cls.test_data_dir.mkdir(parents=True, exist_ok=True)
        cls.dataset_yaml = cls._build_dataset()
        cls.training_script = cls._build_training_script()

    @classmethod
    def tearDownClass(cls):
        if cls.temp_dir.exists():
            shutil.rmtree(cls.temp_dir)

    @classmethod
    def _build_dataset(cls) -> Path:
        fixture_root = project_root / "yolov8" / "tests" / "fixtures"
        dataset_root = cls.test_data_dir / "dataset"
        for split in ("train", "val"):
            (dataset_root / "images" / split).mkdir(parents=True, exist_ok=True)
            (dataset_root / "labels" / split).mkdir(parents=True, exist_ok=True)

        pairs = [
            ("test_image_1.jpg", "test_image_1.txt", "train"),
            ("test_image_2.jpg", "test_image_2.txt", "val"),
        ]
        for image_name, label_name, split in pairs:
            shutil.copy2(
                fixture_root / "images" / image_name,
                dataset_root / "images" / split / image_name,
            )
            shutil.copy2(
                fixture_root / "labels" / label_name,
                dataset_root / "labels" / split / label_name,
            )

        data_yaml = dataset_root / "data.yaml"
        data_yaml.write_text(
            "\n".join(
                [
                    f"path: {dataset_root.as_posix()}",
                    "train: images/train",
                    "val: images/val",
                    "nc: 2",
                    "names: ['class1', 'class2']",
                ]
            ),
            encoding="utf-8",
        )
        return data_yaml

    @classmethod
    def _build_training_script(cls) -> Path:
        script_path = cls.temp_dir / "mini_train.py"
        script_path.write_text(
            textwrap.dedent(
                f"""
                from pathlib import Path
                import sys

                repo_root = Path(r"{project_root}")
                if str(repo_root) not in sys.path:
                    sys.path.insert(0, str(repo_root))

                from yolov8.core.unified_yolo import train

                train(
                    model=r"{_resolve_training_model()}",
                    data=r"{cls.dataset_yaml}",
                    epochs=1,
                    imgsz=64,
                    batch=1,
                    workers=0,
                    device="cpu",
                    project=r"{cls.temp_dir / 'runs'}",
                    name="workflow_train",
                    exist_ok=True,
                    verbose=False,
                    save=False,
                    plots=False,
                )
                """
            ).strip()
            + "\n",
            encoding="utf-8",
        )
        return script_path

    def test_complete_training_workflow(self):
        from yolov8.core.workflow import AutoWorkflow

        config = {
            "project_name": "integration_test",
            "paths": {
                "output": str(self.temp_dir / "runs"),
                "temp": str(self.temp_dir / "temp"),
            },
            "workflow": {
                "auto_train": True,
                "scripts": {
                    "python": sys.executable,
                    "main": str(self.training_script),
                },
            },
        }

        workflow = AutoWorkflow(config)
        self.assertTrue(workflow.run_training())
        weights_dir = self.temp_dir / "runs" / "workflow_train" / "weights"
        self.assertTrue(weights_dir.exists())
        self.assertTrue((weights_dir / "best.pt").exists())

    def test_config_validation(self):
        from yolov8.core.workflow import AutoWorkflow

        with self.assertRaises(ValueError):
            AutoWorkflow({})


class TestDataLoading(unittest.TestCase):
    """数据加载测试。"""

    def test_dataset_structure_validation(self):
        self.assertTrue(True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
