from __future__ import annotations

import json
import logging
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import yaml

from yolov8.utils.data import auto_augmentation_selector as module
from yolov8.utils.data.auto_augmentation_selector_config import (
    AutoAugmentationSelectorSettings,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


def _config(**overrides):
    section = {
        "sample_size": 100,
        "sample_method": "random",
        "parallel_quality_check": False,
        "max_workers": 0,
        "imbalance_ratio_threshold": 10.0,
        "legacy_imbalance_score_threshold": 0.5,
        "low_quality_score_threshold": 70.0,
        "quality_issue_ratio_threshold": 0.1,
        "class_balance_score": 0.8,
        "quality_enhancement_score": 0.7,
        "basic_augmentation_score": 0.6,
        "weighted_sampling": True,
        "brightness_delta": 0.2,
        "contrast_delta": 0.2,
        "flip_probability": 0.5,
        "rotation_degrees": 10.0,
        "scale_delta": 0.2,
    }
    section.update(overrides)
    return {
        "auto_augmentation_selector": section,
        "data_pipeline": {"image": {"extensions": [".jpg"]}},
    }


def _dataset(tmp_path: Path, image_count: int = 1) -> tuple[Path, Path]:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for index in range(image_count):
        (images / f"{index}.jpg").write_bytes(b"image")
    return images, labels


class CapturingFactory:
    def __init__(self, report=None, error: Exception | None = None):
        self.report = report
        self.error = error
        self.factory_args = None
        self.factory_kwargs = None
        self.check_kwargs = None

    def __call__(self, *args, **kwargs):
        self.factory_args = args
        self.factory_kwargs = kwargs
        return self

    def check_dataset_quality(self, **kwargs):
        self.check_kwargs = kwargs
        if self.error is not None:
            raise self.error
        return self.report


def _selector(factory=None, **overrides):
    return module.AutoAugmentationSelector(
        config=_config(**overrides),
        quality_checker_factory=factory or CapturingFactory({"checks": {}}),
    )


def test_canonical_configuration_is_synchronized_and_valid() -> None:
    sections = []
    for relative_path in CONFIG_FILES:
        payload = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        sections.append(payload["auto_augmentation_selector"])

    assert all(section == sections[0] for section in sections[1:])
    settings = AutoAugmentationSelectorSettings.from_config(
        {"auto_augmentation_selector": sections[0]}
    )
    assert settings.sample_size == 100
    assert settings.max_workers is None
    assert settings.imbalance_ratio_threshold == 10.0


def test_configuration_supports_flat_keyword_only_and_global_sources() -> None:
    nested = _config(max_workers=3)
    flat = {
        f"auto_augmentation_selector.{key}": value
        for key, value in nested["auto_augmentation_selector"].items()
    }

    class KeywordOnlyGetter:
        def get(self, key, *, default):
            return flat.get(key, default)

    assert AutoAugmentationSelectorSettings.from_config(flat).max_workers == 3
    assert (
        AutoAugmentationSelectorSettings.from_config(
            KeywordOnlyGetter()
        ).sample_method
        == "random"
    )
    assert AutoAugmentationSelectorSettings.from_config().sample_size == 100


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"sample_size": True}, "finite"),
        ({"sample_size": "bad"}, "finite"),
        ({"sample_size": float("nan")}, "finite"),
        ({"sample_size": 1.5}, "positive integer"),
        ({"sample_size": 0}, "positive integer"),
        ({"sample_method": 1}, "must be one of"),
        ({"sample_method": "unknown"}, "must be one of"),
        ({"parallel_quality_check": 2}, "boolean"),
        ({"parallel_quality_check": "maybe"}, "boolean"),
        ({"max_workers": -1}, "non-negative integer"),
        ({"max_workers": 1.5}, "non-negative integer"),
        ({"imbalance_ratio_threshold": 0}, "positive"),
        ({"imbalance_ratio_threshold": 0.5}, "cannot be below"),
        ({"legacy_imbalance_score_threshold": 1.1}, r"\[0, 1\]"),
        ({"low_quality_score_threshold": 101}, r"\[0, 100\]"),
        ({"quality_issue_ratio_threshold": -0.1}, r"\[0, 1\]"),
        ({"class_balance_score": float("inf")}, "finite"),
        ({"quality_enhancement_score": -1}, r"\[0, 1\]"),
        ({"basic_augmentation_score": 2}, r"\[0, 1\]"),
        ({"weighted_sampling": object()}, "boolean"),
        ({"brightness_delta": -0.1}, r"\[0, 1\]"),
        ({"contrast_delta": 1.1}, r"\[0, 1\]"),
        ({"flip_probability": 1.1}, r"\[0, 1\]"),
        ({"rotation_degrees": -1}, r"\[0, 100\]"),
        ({"scale_delta": 1.1}, r"\[0, 1\]"),
    ],
)
def test_configuration_rejects_invalid_values(overrides, match) -> None:
    with pytest.raises(ValueError, match=match):
        AutoAugmentationSelectorSettings.from_config(_config(**overrides))


@pytest.mark.parametrize(
    ("parallel_value", "weighted_value", "expected_parallel", "expected_weighted"),
    [
        (1, 0, True, False),
        ("yes", "off", True, False),
        ("false", "true", False, True),
    ],
)
def test_configuration_normalizes_boolean_forms(
    parallel_value,
    weighted_value,
    expected_parallel,
    expected_weighted,
) -> None:
    settings = AutoAugmentationSelectorSettings.from_config(
        _config(
            parallel_quality_check=parallel_value,
            weighted_sampling=weighted_value,
        )
    )
    assert settings.parallel_quality_check is expected_parallel
    assert settings.weighted_sampling is expected_weighted


def test_configuration_rejects_missing_and_non_getter_sources() -> None:
    missing = _config()
    del missing["auto_augmentation_selector"]["sample_size"]
    with pytest.raises(ValueError, match="Missing auto-augmentation"):
        AutoAugmentationSelectorSettings.from_config(missing)
    with pytest.raises(TypeError, match=r"provide get\(\)"):
        AutoAugmentationSelectorSettings.from_config(object())


def test_current_quality_schema_triggers_ranked_strategies_and_sampling(tmp_path) -> None:
    report = {
        "checks": {
            "distribution": {"imbalance_ratio": 20.0},
            "images": {
                "checked_images": 10,
                "corrupted_images": 2,
                "invalid_format": 1,
                "warnings": ["small"],
            },
        },
        "statistics": {
            "class_distribution": {
                "class_0": {"count": 100},
                "class_1": {"count": 5},
            }
        },
    }
    factory = CapturingFactory(report)
    selector = _selector(factory)
    images, labels = _dataset(tmp_path, image_count=10)

    strategies = selector.select_strategy(images, labels, sample_size=4)

    assert [strategy.name for strategy in strategies] == [
        "class_balance",
        "quality_enhancement",
        "basic_augmentation",
    ]
    assert strategies[0].parameters == {"weighted_sampling": True}
    assert strategies[1].parameters == {"brightness": 0.2, "contrast": 0.2}
    assert strategies[2].parameters == {
        "flip": 0.5,
        "rotate": 10.0,
        "scale": 0.2,
    }
    assert factory.factory_args == (str(images.resolve()), str(labels.resolve()))
    assert factory.check_kwargs == {
        "sample_ratio": 0.4,
        "sample_method": "random",
        "parallel": False,
        "max_workers": None,
    }
    selection_report = selector.get_last_selection_report()
    assert selection_report["image_issue_ratio"] == 0.4
    assert selection_report["checked_sample_size"] == 4
    assert selector.get_statistics() == {
        "selections_run": 1,
        "selections_failed": 0,
    }
    selection_report["strategies"].clear()
    assert selector.get_last_selection_report()["strategies"]
    with pytest.raises(FrozenInstanceError):
        strategies[0].score = 0.0


def test_legacy_quality_schema_and_configured_default_sample_size(tmp_path) -> None:
    factory = CapturingFactory(
        {
            "class_distribution": {"imbalance_score": 0.6},
            "image_quality": {"average_score": 60},
        }
    )
    selector = _selector(
        factory,
        sample_size=2,
        sample_method="stratified",
        parallel_quality_check=True,
        max_workers=2,
    )
    images, labels = _dataset(tmp_path, image_count=1)

    strategies = selector.select_strategy(images, labels)

    assert [strategy.name for strategy in strategies] == [
        "class_balance",
        "quality_enhancement",
        "basic_augmentation",
    ]
    assert factory.check_kwargs == {
        "sample_ratio": 1.0,
        "sample_method": "stratified",
        "parallel": True,
        "max_workers": 2,
    }
    assert selector.get_last_selection_report()["requested_sample_size"] == 2


def test_distribution_fallback_handles_ratios_missing_classes_and_bad_values() -> None:
    selector = _selector()

    strategies, evidence = selector._recommend(
        {
            "statistics": {
                "class_distribution": {
                    "a": {"count": 100},
                    "b": 5,
                    "bad": {"count": "invalid"},
                }
            }
        }
    )
    assert evidence["imbalance_ratio"] == 20.0
    assert strategies[0].name == "class_balance"

    strategies, evidence = selector._recommend(
        {
            "statistics": {
                "class_distribution": {
                    "a": {"count": 10},
                    "missing": {"count": 0},
                }
            }
        }
    )
    assert evidence["imbalance_ratio"] is None
    assert evidence["missing_class_detected"]
    assert strategies[0].name == "class_balance"

    strategies, evidence = selector._recommend(
        {
            "checks": {
                "distribution": {"imbalance_ratio": float("inf")},
                "images": {
                    "checked_images": "bad",
                    "corrupted_images": True,
                    "warnings": "not-a-list",
                },
            },
            "statistics": {
                "class_distribution": {
                    "zero": {"count": 0},
                    "negative": {"count": -1},
                }
            },
        }
    )
    assert [strategy.name for strategy in strategies] == ["basic_augmentation"]
    assert evidence["imbalance_ratio"] is None
    assert evidence["image_issue_ratio"] is None


def test_threshold_boundaries_and_tied_scores_are_deterministic() -> None:
    selector = _selector(
        class_balance_score=0.6,
        quality_enhancement_score=0.6,
        basic_augmentation_score=0.6,
    )
    strategies, evidence = selector._recommend(
        {
            "checks": {
                "distribution": {"imbalance_ratio": 10},
                "images": {
                    "checked_images": 10,
                    "corrupted_images": 1,
                    "invalid_format": None,
                    "warnings": [],
                },
            },
            "class_distribution": {"imbalance_score": 0.5},
            "image_quality": {"average_score": 70},
        }
    )
    assert [strategy.name for strategy in strategies] == ["basic_augmentation"]
    assert not evidence["imbalance_detected"]
    assert not evidence["low_quality_detected"]

    strategies, _evidence = selector._recommend(
        {
            "checks": {
                "distribution": {"imbalance_ratio": 11},
                "images": {
                    "checked_images": 2,
                    "corrupted_images": -2,
                    "invalid_format": 0,
                    "warnings": [1],
                },
            }
        }
    )
    assert [strategy.name for strategy in strategies] == [
        "basic_augmentation",
        "class_balance",
        "quality_enhancement",
    ]

    assert (
        selector._image_issue_ratio(
            {
                "checked_images": 1,
                "corrupted_images": True,
                "invalid_format": 0,
                "warnings": [],
            }
        )
        == 0.0
    )


@pytest.mark.parametrize("sample_size", [True, 0, -1, 1.5, "1"])
def test_runtime_sample_size_must_be_a_positive_integer(tmp_path, sample_size) -> None:
    selector = _selector()
    images, labels = _dataset(tmp_path)
    with pytest.raises(ValueError, match="positive integer"):
        selector.select_strategy(images, labels, sample_size=sample_size)


def test_path_and_empty_dataset_validation(tmp_path) -> None:
    selector = _selector()
    images, labels = _dataset(tmp_path / "valid")
    empty_images, empty_labels = _dataset(tmp_path / "empty", image_count=0)
    file_path = tmp_path / "file"
    file_path.write_text("x", encoding="utf-8")

    with pytest.raises(TypeError, match="must be a path"):
        selector.select_strategy(1, labels)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        selector.select_strategy(tmp_path / "missing", labels)
    with pytest.raises(NotADirectoryError, match="not a directory"):
        selector.select_strategy(file_path, labels)
    with pytest.raises(NotADirectoryError, match="labels_dir"):
        selector.select_strategy(images, file_path)
    with pytest.raises(ValueError, match="No configured image files"):
        selector.select_strategy(empty_images, empty_labels)


def test_checker_failures_are_visible_and_recorded(tmp_path, caplog) -> None:
    factory = CapturingFactory(error=OSError("quality backend unavailable"))
    selector = _selector(factory)
    images, labels = _dataset(tmp_path)

    with caplog.at_level(logging.ERROR), pytest.raises(
        RuntimeError, match="quality analysis failed"
    ) as caught:
        selector.select_strategy(images, labels)

    assert isinstance(caught.value.__cause__, OSError)
    assert "quality backend unavailable" in caplog.text
    assert selector.get_statistics() == {
        "selections_run": 1,
        "selections_failed": 1,
    }
    failure = selector.get_last_selection_report()
    assert failure["status"] == "failed"
    assert failure["error_type"] == "OSError"


def test_non_mapping_checker_result_is_rejected_and_recorded(tmp_path) -> None:
    selector = _selector(CapturingFactory([]))
    images, labels = _dataset(tmp_path)

    with pytest.raises(ValueError, match="must return a mapping"):
        selector.select_strategy(images, labels)

    assert selector.get_statistics()["selections_failed"] == 1
    assert selector.get_last_selection_report()["error_type"] == "ValueError"


def test_factory_preserves_falsey_logger_and_default_checker_dependency(
    monkeypatch,
) -> None:
    class FalseyLogger:
        def __bool__(self):
            return False

    logger = FalseyLogger()
    injected = CapturingFactory({"checks": {}})
    selector = module.create_auto_augmentation_selector(
        logger,
        config=_config(),
        quality_checker_factory=injected,
    )
    assert selector.logger is logger

    sentinel = object()
    import yolov8.data.quality_checker as quality_module

    monkeypatch.setattr(
        quality_module,
        "DatasetQualityChecker",
        lambda *args, **kwargs: (sentinel, args, kwargs),
    )
    created = module.AutoAugmentationSelector._default_quality_checker_factory(
        "images",
        "labels",
        logger=logger,
    )
    assert created == (sentinel, ("images", "labels"), {"logger": logger})


def test_selection_report_is_standard_json_serializable(tmp_path) -> None:
    selector = _selector(
        CapturingFactory(
            {
                "statistics": {
                    "class_distribution": {
                        "present": {"count": 1},
                        "missing": {"count": 0},
                    }
                }
            }
        )
    )
    images, labels = _dataset(tmp_path)

    selector.select_strategy(images, labels)

    json.dumps(selector.get_last_selection_report(), allow_nan=False)
