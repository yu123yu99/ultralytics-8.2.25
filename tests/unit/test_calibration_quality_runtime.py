from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from yolov8.vision import calibration_quality as quality_module
from yolov8.vision.calibration_quality import CalibrationQualityChecker
from yolov8.vision.calibration_quality_config import (
    CONFIG_PREFIX,
    CalibrationQualitySettings,
    SyntheticCalibrationSettings,
)
from yolov8.vision.calibration_synthetic import SyntheticChessboardGenerator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


def quality_settings(**overrides) -> CalibrationQualitySettings:
    values = {
        "rms_excellent_px": 0.5,
        "rms_good_px": 1.0,
        "rms_warn_px": 2.0,
        "rms_balance_max_delta_px": 0.5,
        "distortion_probe_radius_normalized": 0.5,
        "distortion_relative_displacement_max": 0.2,
        "baseline_min_m": 0.000001,
        "baseline_max_m": 1.0,
        "q_baseline_epsilon": 0.000000001,
    }
    values.update(overrides)
    return CalibrationQualitySettings(**values)


def synthetic_settings(**overrides) -> SyntheticCalibrationSettings:
    values = {
        "pattern_cols": 9,
        "pattern_rows": 6,
        "square_size_m": 0.025,
        "image_width": 160,
        "image_height": 120,
        "num_images": 10,
        "seed": 42,
        "focal_length_px": 180.0,
        "baseline_m": 0.06,
        "grid_border_squares": 2,
        "supersample_scale": 1,
        "rotation_xy_max_rad": 0.15,
        "rotation_z_max_rad": 0.1,
        "translation_xy_max_m": 0.05,
        "depth_min_m": 0.8,
        "depth_max_m": 1.2,
        "minimum_pairs": 10,
        "persistence_atol": 0.00000001,
    }
    values.update(overrides)
    return SyntheticCalibrationSettings(**values)


def flat_config() -> dict[str, object]:
    quality = quality_settings()
    synthetic = synthetic_settings()
    values = {
        f"{CONFIG_PREFIX}.quality.{name}": getattr(quality, name)
        for name in quality.__dataclass_fields__
    }
    values.update(
        {
            f"{CONFIG_PREFIX}.synthetic.{name}": getattr(synthetic, name)
            for name in synthetic.__dataclass_fields__
        }
    )
    return values


def valid_calibration(**overrides):
    q_matrix = np.eye(4, dtype=np.float64)
    q_matrix[3, 2] = -1.0 / 0.06
    payload = {
        "rms_error": 0.2,
        "rms_left": 0.2,
        "rms_right": 0.2,
        "Q": q_matrix,
        "dist_coeffs_left": np.zeros(5),
        "dist_coeffs_right": np.zeros(5),
        "baseline": 0.06,
    }
    payload.update(overrides)
    return payload


def test_calibration_quality_config_is_synchronized() -> None:
    sections = []
    for relative_path in CONFIG_FILES:
        document = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        sections.append(document["vision"]["calibration_quality"])
    assert all(section == sections[0] for section in sections[1:])


def test_settings_support_flat_nested_and_keyword_only_configs() -> None:
    flat = flat_config()
    nested = {
        "vision": {
            "calibration_quality": {
                "quality": {
                    name: getattr(quality_settings(), name)
                    for name in quality_settings().__dataclass_fields__
                },
                "synthetic": {
                    name: getattr(synthetic_settings(), name)
                    for name in synthetic_settings().__dataclass_fields__
                },
            }
        }
    }

    class KeywordOnly:
        def get(self, key, *, default):
            return flat.get(key, default)

    assert CalibrationQualitySettings.from_config(flat) == quality_settings()
    assert SyntheticCalibrationSettings.from_config(nested) == synthetic_settings()
    assert CalibrationQualitySettings.from_config(KeywordOnly()) == quality_settings()


def test_settings_reject_missing_or_incompatible_config() -> None:
    with pytest.raises(ValueError, match="Missing"):
        CalibrationQualitySettings.from_config({})
    with pytest.raises(TypeError, match="provide get"):
        CalibrationQualitySettings.from_config(object())


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("rms_excellent_px", True),
        ("rms_good_px", "bad"),
        ("rms_warn_px", float("nan")),
        ("q_baseline_epsilon", 0),
    ],
)
def test_quality_config_rejects_invalid_numbers(key, value) -> None:
    config = flat_config()
    config[f"{CONFIG_PREFIX}.quality.{key}"] = value
    with pytest.raises(ValueError):
        CalibrationQualitySettings.from_config(config)


@pytest.mark.parametrize(
    "overrides",
    [
        {"rms_excellent_px": 0},
        {"rms_excellent_px": 1.1, "rms_good_px": 1.0},
        {"baseline_min_m": 1.0, "baseline_max_m": 1.0},
        {"rms_warn_px": True},
    ],
)
def test_quality_settings_validate_direct_construction(overrides) -> None:
    values = asdict(quality_settings())
    values.update(overrides)
    with pytest.raises(ValueError):
        CalibrationQualitySettings(**values)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("pattern_cols", True),
        ("pattern_rows", 1),
        ("image_width", 1.5),
        ("image_height", "bad"),
        ("seed", -1),
        ("square_size_m", "bad"),
        ("baseline_m", float("inf")),
    ],
)
def test_synthetic_config_rejects_invalid_values(key, value) -> None:
    config = flat_config()
    config[f"{CONFIG_PREFIX}.synthetic.{key}"] = value
    with pytest.raises(ValueError):
        SyntheticCalibrationSettings.from_config(config)


@pytest.mark.parametrize(
    "overrides",
    [
        {"pattern_cols": True},
        {"pattern_rows": 1},
        {"seed": True},
        {"square_size_m": 0},
        {"focal_length_px": float("nan")},
        {"depth_min_m": 1.2, "depth_max_m": 1.2},
        {"num_images": 9},
    ],
)
def test_synthetic_settings_validate_direct_construction(overrides) -> None:
    values = asdict(synthetic_settings())
    values.update(overrides)
    with pytest.raises(ValueError):
        SyntheticCalibrationSettings(**values)


def test_checker_grades_valid_and_warning_calibrations() -> None:
    checker = CalibrationQualityChecker(settings=quality_settings())
    assert checker.check(valid_calibration())["grade"] == "EXCELLENT"
    assert checker.check(valid_calibration(rms_error=0.8))["grade"] == "GOOD"
    elevated = checker.check(valid_calibration(rms_error=1.5))
    assert elevated["grade"] == "WARN"
    assert elevated["passed"] is False
    high = checker.check(valid_calibration(rms_error=2.1))
    assert high["grade"] == "FAIL"
    assert high["critical_issue_count"] == 1


def test_checker_reports_balance_distortion_and_large_baseline_warnings() -> None:
    checker = CalibrationQualityChecker(settings=quality_settings())
    distorted = np.array([0.0, 0.0, 0.5, 0.5, 0.0])
    report = checker.check(
        valid_calibration(
            rms_left=0.1,
            rms_right=0.8,
            dist_coeffs_left=distorted,
            baseline=1.1,
        )
    )
    assert report["grade"] == "WARN"
    assert len(report["issues"]) == 3


@pytest.mark.parametrize(
    "q_value",
    [
        None,
        "bad",
        np.eye(3),
        np.full((4, 4), np.nan),
        np.eye(4),
    ],
)
def test_checker_rejects_invalid_q_matrices(q_value) -> None:
    report = CalibrationQualityChecker(settings=quality_settings()).check(
        valid_calibration(Q=q_value)
    )
    assert report["grade"] == "FAIL"
    assert report["critical_issue_count"] == 1


@pytest.mark.parametrize(
    "distortion",
    [
        None,
        "bad",
        [],
        [0.0, float("inf"), 0.0, 0.0, 0.0],
    ],
)
def test_checker_rejects_invalid_distortion(distortion) -> None:
    report = CalibrationQualityChecker(settings=quality_settings()).check(
        valid_calibration(dist_coeffs_left=distortion)
    )
    assert report["grade"] == "FAIL"
    assert report["critical_issue_count"] == 1


def test_checker_handles_distortion_projection_failure(monkeypatch) -> None:
    def fail_projection(*_args, **_kwargs):
        raise cv2.error("projection failed")

    monkeypatch.setattr(quality_module.cv2, "projectPoints", fail_projection)
    report = CalibrationQualityChecker(settings=quality_settings()).check(
        valid_calibration()
    )
    assert report["grade"] == "FAIL"
    assert report["critical_issue_count"] == 2


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("rms_error", None),
        ("rms_left", True),
        ("rms_right", "bad"),
        ("baseline", float("nan")),
    ],
)
def test_checker_rejects_missing_or_nonfinite_metrics(key, value) -> None:
    report = CalibrationQualityChecker(settings=quality_settings()).check(
        valid_calibration(**{key: value})
    )
    assert report["grade"] == "FAIL"
    report_key = {
        "rms_error": "rms",
        "baseline": "baseline_m",
    }.get(key, key)
    assert report[report_key] is None


def test_checker_rejects_tiny_baseline_and_invalid_input_contract() -> None:
    checker = CalibrationQualityChecker(settings=quality_settings())
    report = checker.check(valid_calibration(baseline=0.0))
    assert report["grade"] == "FAIL"
    with pytest.raises(TypeError, match="mapping"):
        checker.check(None)
    with pytest.raises(ValueError, match="not both"):
        CalibrationQualityChecker({}, settings=quality_settings())


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"pattern_size": (9,)}, "exactly two"),
        ({"pattern_size": (1, 6)}, "at least"),
        ({"image_size": "640x480"}, "exactly two"),
        ({"num_images": 0}, "at least"),
        ({"num_images": 1.5}, "integer"),
        ({"num_images": "bad"}, "integer"),
        ({"square_size_m": True}, "positive"),
        ({"square_size_m": "bad"}, "positive"),
        ({"square_size_m": float("nan")}, "positive"),
        ({"seed": True}, "integer"),
    ],
)
def test_generator_rejects_invalid_overrides(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        SyntheticChessboardGenerator(settings=synthetic_settings(), **kwargs)


def test_generator_rejects_config_and_settings_together() -> None:
    with pytest.raises(ValueError, match="not both"):
        SyntheticChessboardGenerator(
            config=flat_config(),
            settings=synthetic_settings(),
        )


def test_generator_is_deterministic_and_returns_aligned_grayscale_pairs() -> None:
    settings = synthetic_settings(num_images=10, supersample_scale=1)
    first = SyntheticChessboardGenerator(settings=settings, seed=7)
    second = SyntheticChessboardGenerator(settings=settings, seed=7)
    first_left, first_right = first.generate_pairs()
    second_left, second_right = second.generate_pairs()

    assert len(first_left) == len(first_right) == 10
    assert first_left[0].shape == (120, 160)
    assert first_left[0].dtype == np.uint8
    assert np.array_equal(first_left[0], second_left[0])
    assert np.array_equal(first_right[-1], second_right[-1])


def test_generator_supersampling_returns_requested_output_shape() -> None:
    generator = SyntheticChessboardGenerator(
        settings=synthetic_settings(
            image_width=80,
            image_height=60,
            supersample_scale=2,
        ),
        num_images=1,
    )
    left, right = generator.generate_pairs()
    assert left[0].shape == right[0].shape == (60, 80)


class FakeGenerator:
    def __init__(self, *_args, **_kwargs) -> None:
        self.pattern_size = (9, 6)
        self.square_size_m = 0.025
        self.image_size = (32, 24)
        self.num_images = 10

    def generate_pairs(self):
        image = np.zeros((24, 32), dtype=np.uint8)
        return [image.copy() for _ in range(10)], [image.copy() for _ in range(10)]


def install_fake_smoke_dependencies(monkeypatch, calibrator_type) -> None:
    from yolov8.vision import camera_calibration

    monkeypatch.setattr(
        quality_module.SyntheticCalibrationSettings,
        "from_config",
        classmethod(lambda _cls, _config=None: synthetic_settings()),
    )
    monkeypatch.setattr(
        quality_module,
        "SyntheticChessboardGenerator",
        FakeGenerator,
    )
    monkeypatch.setattr(
        camera_calibration,
        "CameraCalibrator",
        calibrator_type,
    )


class BaseFakeCalibrator:
    def __init__(self, *_args, **_kwargs) -> None:
        self.q_matrix = valid_calibration()["Q"]

    def add_calibration_image(self, *_args) -> bool:
        return True

    def calibrate_stereo(self, image_size):
        assert image_size == (32, 24)
        return valid_calibration()

    def save_calibration(self, _path) -> None:
        return None

    @staticmethod
    def load_calibration(_path):
        return {"Q": valid_calibration()["Q"]}


def test_smoke_returns_collection_failure(monkeypatch) -> None:
    class Calibrator(BaseFakeCalibrator):
        def add_calibration_image(self, *_args):
            raise RuntimeError("collect")

    install_fake_smoke_dependencies(monkeypatch, Calibrator)
    result = quality_module.run_calibration_smoke_test()
    assert result["success"] is False
    assert "collection failed" in result["message"]


def test_smoke_returns_insufficient_pair_failure(monkeypatch) -> None:
    class Calibrator(BaseFakeCalibrator):
        def add_calibration_image(self, *_args):
            return False

    install_fake_smoke_dependencies(monkeypatch, Calibrator)
    result = quality_module.run_calibration_smoke_test()
    assert result["success"] is False
    assert result["num_pairs_used"] == 0


def test_smoke_returns_calibration_failure(monkeypatch) -> None:
    class Calibrator(BaseFakeCalibrator):
        def calibrate_stereo(self, image_size):
            raise RuntimeError("calibrate")

    install_fake_smoke_dependencies(monkeypatch, Calibrator)
    result = quality_module.run_calibration_smoke_test()
    assert result["success"] is False
    assert "Stereo calibration failed" in result["message"]


def test_smoke_marks_persistence_exception_as_fail(monkeypatch) -> None:
    class Calibrator(BaseFakeCalibrator):
        def save_calibration(self, _path):
            raise OSError("disk")

    install_fake_smoke_dependencies(monkeypatch, Calibrator)
    result = quality_module.run_calibration_smoke_test()
    assert result["quality_report"]["grade"] == "FAIL"
    assert "persistence failed" in result["quality_report"]["issues"][-1]


@pytest.mark.parametrize(
    "loaded_q",
    [
        None,
        np.eye(3),
        np.zeros((4, 4)),
    ],
)
def test_smoke_marks_q_persistence_mismatch_as_fail(monkeypatch, loaded_q) -> None:
    class Calibrator(BaseFakeCalibrator):
        @staticmethod
        def load_calibration(_path):
            return {"Q": loaded_q}

    install_fake_smoke_dependencies(monkeypatch, Calibrator)
    result = quality_module.run_calibration_smoke_test()
    assert result["success"] is False
    assert result["quality_report"]["grade"] == "FAIL"


def test_private_helpers_cover_invalid_projection_and_failure_defaults(monkeypatch) -> None:
    monkeypatch.setattr(
        quality_module.cv2,
        "projectPoints",
        lambda *_args, **_kwargs: (
            np.full((8, 1, 2), np.nan),
            None,
        ),
    )
    with pytest.raises(ValueError, match="NaN"):
        quality_module._distortion_relative_displacement(np.zeros(5), 0.5)

    failure = quality_module._smoke_failure("failed", collected=2)
    assert failure["quality_report"] == {}
    assert quality_module._rounded(None) is None
