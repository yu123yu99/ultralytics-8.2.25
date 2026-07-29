from __future__ import annotations

import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

import yolov8.utils.ai.curriculum_planning as planning_module
from yolov8.utils.ai.curriculum_config import CurriculumSettings
from yolov8.utils.ai.curriculum_learning import (
    CurriculumLearning,
    SampleDifficulty,
    create_curriculum_learning,
)
from yolov8.utils.ai.curriculum_metrics import (
    DifficultyScorer,
    YoloObject,
    estimate_occlusion,
    parse_yolo_label,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class FakeConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = _config_values()
        if values:
            self.values.update(values)

    def get(self, key: str, default: object = None) -> object:
        return self.values.get(key, default)


def _config_values() -> dict[str, object]:
    prefix = "ai.curriculum_learning"
    return {
        f"{prefix}.data.image_extensions": [".jpg", ".jpeg", ".png", ".bmp"],
        f"{prefix}.data.recursive": False,
        f"{prefix}.data.default_sample_size": None,
        f"{prefix}.data.random_seed": 7,
        f"{prefix}.data.max_reported_errors": 10,
        f"{prefix}.scoring.weights": {
            "object_count": 0.2,
            "object_size": 0.25,
            "object_density": 0.15,
            "occlusion": 0.15,
            "image_complexity": 0.15,
            "class_diversity": 0.1,
        },
        f"{prefix}.scoring.references.object_count": 10,
        f"{prefix}.scoring.references.object_area": 0.1,
        f"{prefix}.scoring.references.object_density": 0.5,
        f"{prefix}.scoring.references.class_diversity": 5,
        f"{prefix}.scoring.references.texture_variance": 1000,
        f"{prefix}.scoring.edges.low_threshold": 50,
        f"{prefix}.scoring.edges.high_threshold": 150,
        f"{prefix}.scoring.complexity_weights.edge": 0.6,
        f"{prefix}.scoring.complexity_weights.texture": 0.4,
        f"{prefix}.planning.supported_strategies": [
            "linear",
            "exponential",
            "adaptive",
        ],
        f"{prefix}.planning.default_strategy": "linear",
        f"{prefix}.planning.default_num_stages": 5,
        f"{prefix}.planning.exponential_growth": 2.0,
        f"{prefix}.schedule.epochs_per_stage": 10,
        f"{prefix}.schedule.warmup_epochs": 3,
    }


def _write_image(path: Path, value: int = 64) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((32, 48, 3), value, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def _write_label(path: Path, content: str = "0 0.5 0.5 0.2 0.2\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _sample(index: int, score: float) -> SampleDifficulty:
    return SampleDifficulty(
        image_path=f"image_{index}.jpg",
        label_path=f"image_{index}.txt",
        difficulty_score=score,
        factors={},
    )


def _nested_value(data: dict[str, object], dotted_key: str) -> object:
    value: object = data
    for part in dotted_key.split("."):
        assert isinstance(value, dict)
        value = value[part]
    return value


def test_settings_validate_complete_policy_and_weight_sums() -> None:
    settings = CurriculumSettings.from_config(FakeConfig())
    assert settings.default_num_stages == 5
    assert settings.image_extensions == (".jpg", ".jpeg", ".png", ".bmp")

    invalid = copy.deepcopy(_config_values())
    weights = copy.deepcopy(invalid["ai.curriculum_learning.scoring.weights"])
    assert isinstance(weights, dict)
    weights["object_count"] = 0.3
    invalid["ai.curriculum_learning.scoring.weights"] = weights
    with pytest.raises(ValueError, match="权重之和"):
        CurriculumSettings.from_config(FakeConfig(invalid))

    with pytest.raises(ValueError, match="low < high"):
        CurriculumSettings.from_config(
            FakeConfig(
                {
                    "ai.curriculum_learning.scoring.edges.low_threshold": 200,
                    "ai.curriculum_learning.scoring.edges.high_threshold": 100,
                }
            )
        )


def test_parse_yolo_detection_and_polygon_labels_strictly(tmp_path: Path) -> None:
    label = tmp_path / "sample.txt"
    _write_label(
        label,
        "0 0.5 0.5 0.2 0.4\n"
        "1 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4\n",
    )
    objects = parse_yolo_label(label)
    assert len(objects) == 2
    assert objects[0].as_tuple() == (0, 0.5, 0.5, 0.2, 0.4)
    assert objects[1].as_tuple() == pytest.approx(
        (1, 0.25, 0.25, 0.3, 0.3)
    )

    _write_label(label, "0 0.5 0.5 0.2 0.2\n1 bad 0.5 0.2 0.2\n")
    with pytest.raises(ValueError, match="第 2 行"):
        parse_yolo_label(label)

    _write_label(label, "0 0.05 0.5 0.2 0.2\n")
    with pytest.raises(ValueError, match="超出"):
        parse_yolo_label(label)


def test_occlusion_uses_containment_evidence_not_diluted_iou() -> None:
    large = YoloObject(0, 0.5, 0.5, 0.8, 0.8)
    contained = YoloObject(1, 0.5, 0.5, 0.2, 0.2)
    assert estimate_occlusion([large, contained]) == pytest.approx(1.0)
    assert estimate_occlusion([large]) == 0.0


def test_object_density_measures_occupied_area_not_object_count() -> None:
    scorer = DifficultyScorer(CurriculumSettings.from_config(FakeConfig()))
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    box = YoloObject(0, 0.5, 0.5, 0.2, 0.2)
    _, single_factors = scorer.calculate(image, [box])
    _, duplicate_factors = scorer.calculate(image, [box, box])
    assert duplicate_factors["object_count"] > single_factors["object_count"]
    assert duplicate_factors["object_density"] == pytest.approx(
        single_factors["object_density"]
    )


def test_analysis_handles_nested_images_and_reports_corrupt_samples(
    tmp_path: Path,
) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    _write_image(images / "valid.JPG")
    _write_label(labels / "valid.txt")
    _write_image(images / "nested" / "polygon.png")
    _write_label(
        labels / "nested" / "polygon.txt",
        "1 0.2 0.2 0.4 0.2 0.4 0.4 0.2 0.4\n",
    )
    _write_image(images / "nested" / "missing.bmp")
    _write_image(images / "broken.png")
    _write_label(labels / "broken.txt", "0 0.5 0.5 -0.2 0.2\n")

    manager = CurriculumLearning(
        config=FakeConfig({"ai.curriculum_learning.data.recursive": True})
    )
    samples = manager.analyze_dataset(images, labels)
    assert [Path(sample.image_path).name for sample in samples] == [
        "valid.JPG",
        "polygon.png",
    ]
    assert all(0.0 <= sample.difficulty_score <= 1.0 for sample in samples)
    assert all(
        0.0 <= factor <= 1.0
        for sample in samples
        for factor in sample.factors.values()
    )

    stats = manager.get_statistics()
    assert stats["total_samples_analyzed"] == 2
    assert stats["total_samples_failed"] == 2
    assert stats["analysis_coverage_rate"] == pytest.approx(0.5)
    assert stats["last_analysis"]["discovered_samples"] == 4
    assert stats["last_analysis"]["failed_samples"] == 2
    assert len(stats["last_analysis"]["errors"]) == 2


def test_analysis_sampling_is_repeatable_and_validates_inputs(
    tmp_path: Path,
) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    for index in range(6):
        _write_image(images / f"{index}.jpg", value=index)
        _write_label(labels / f"{index}.txt")

    manager = CurriculumLearning(config=FakeConfig())
    first = manager.analyze_dataset(images, labels, sample_size=3)
    second = manager.analyze_dataset(images, labels, sample_size=3)
    assert [sample.image_path for sample in first] == [
        sample.image_path for sample in second
    ]
    with pytest.raises(ValueError, match="sample_size"):
        manager.analyze_dataset(images, labels, sample_size=0)
    with pytest.raises(FileNotFoundError):
        manager.analyze_dataset(tmp_path / "absent", labels)


@pytest.mark.parametrize("strategy", ["linear", "exponential", "adaptive"])
def test_curriculum_strategies_are_cumulative_and_cover_every_sample(
    strategy: str,
) -> None:
    manager = CurriculumLearning(config=FakeConfig())
    samples = [_sample(index, index / 9) for index in reversed(range(10))]
    curriculum = manager.create_curriculum(
        samples,
        num_stages=4,
        strategy=strategy,
    )

    assert set(curriculum) == {0, 1, 2, 3}
    assert [len(curriculum[index]) for index in range(4)] == sorted(
        len(curriculum[index]) for index in range(4)
    )
    assert all(
        set(curriculum[index - 1]).issubset(curriculum[index])
        for index in range(1, 4)
    )
    assert curriculum[3] == [f"image_{index}.jpg" for index in range(10)]
    assert manager.get_statistics()["last_curriculum"]["final_stage_coverage"] == 1.0


def test_curriculum_rejects_invalid_scores_duplicates_and_strategy() -> None:
    manager = CurriculumLearning(config=FakeConfig())
    with pytest.raises(ValueError, match="不能为空"):
        manager.create_curriculum([])
    with pytest.raises(ValueError, match="重复"):
        manager.create_curriculum([_sample(0, 0.1), _sample(0, 0.2)])
    with pytest.raises(ValueError, match="difficulty_score"):
        manager.create_curriculum([_sample(0, float("nan"))])
    with pytest.raises(ValueError, match="strategy"):
        manager.create_curriculum([_sample(0, 0.1)], strategy="unknown")


def test_schedule_drives_warmup_and_epoch_sample_selection() -> None:
    manager = CurriculumLearning(config=FakeConfig())
    curriculum = {
        0: ["easy.jpg"],
        1: ["easy.jpg", "medium.jpg"],
        2: ["easy.jpg", "medium.jpg", "hard.jpg"],
    }
    schedule = manager.get_training_schedule(
        curriculum,
        epochs_per_stage=2,
        warmup_epochs=1,
    )
    assert schedule["total_epochs"] == 7
    assert schedule["warmup"]["image_paths"] == ["easy.jpg"]
    assert manager.get_stage_for_epoch(schedule, 0) == 0
    assert manager.get_stage_for_epoch(schedule, 2) == 0
    assert manager.get_stage_for_epoch(schedule, 3) == 1
    assert manager.get_stage_for_epoch(schedule, 6) == 2
    selected = manager.get_samples_for_epoch(schedule, 6)
    selected.append("mutated.jpg")
    assert "mutated.jpg" not in schedule["stages"][2]["image_paths"]
    with pytest.raises(ValueError, match="epoch"):
        manager.get_samples_for_epoch(schedule, 7)

    with pytest.raises(ValueError, match="未累积"):
        manager.get_training_schedule({0: ["easy.jpg"], 1: ["hard.jpg"]})


def test_export_is_atomic_and_counts_unique_samples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = CurriculumLearning(config=FakeConfig())
    curriculum = {
        0: ["easy.jpg"],
        1: ["easy.jpg", "hard.jpg"],
    }
    target = manager.export_curriculum(curriculum, tmp_path / "plan.json")
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["total_samples"] == 2
    assert payload["total_assignments"] == 3
    assert payload["cumulative"] is True

    monkeypatch.setattr(planning_module, "atomic_write", lambda *_a, **_k: False)
    with pytest.raises(OSError, match="原子写入失败"):
        manager.export_curriculum(curriculum, tmp_path / "failed.json")


def test_factory_preserves_logger_position_and_accepts_config() -> None:
    logger = object()
    manager = create_curriculum_learning(logger, config=FakeConfig())
    assert manager.logger is logger


@pytest.mark.parametrize(
    "relative_path",
    [
        "yolov8/config/default_config.yaml",
        "yolov8/config.yaml",
        "config.example.yaml",
    ],
)
def test_canonical_configs_contain_valid_curriculum_policy(
    relative_path: str,
) -> None:
    data = yaml.safe_load(
        (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
    )
    flat = {
        key: _nested_value(data, key)
        for key in _config_values()
    }
    settings = CurriculumSettings.from_config(FakeConfig(flat))
    assert settings.default_strategy == "linear"
