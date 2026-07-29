"""Stereo calibration quality assessment and hardware-free smoke validation."""

from __future__ import annotations

import logging
import math
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from yolov8.vision.calibration_quality_config import (
    CalibrationQualitySettings,
    SyntheticCalibrationSettings,
)
from yolov8.vision.calibration_synthetic import SyntheticChessboardGenerator


logger = logging.getLogger(__name__)


def _finite_metric(
    payload: Mapping[str, Any],
    key: str,
    issues: list[str],
    critical_issues: list[str],
) -> float | None:
    if key not in payload or payload[key] is None:
        message = f"{key} is missing"
        issues.append(message)
        critical_issues.append(message)
        return None
    value = payload[key]
    if isinstance(value, bool):
        message = f"{key} must be a finite number"
        issues.append(message)
        critical_issues.append(message)
        return None
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError):
        normalized = math.nan
    if not math.isfinite(normalized):
        message = f"{key} must be a finite number"
        issues.append(message)
        critical_issues.append(message)
        return None
    return normalized


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def _distortion_relative_displacement(
    coefficients: np.ndarray,
    radius: float,
) -> float:
    angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    object_points = np.array(
        [
            [radius * np.cos(angle), radius * np.sin(angle), 1.0]
            for angle in angles
        ],
        dtype=np.float64,
    )
    projected, _ = cv2.projectPoints(
        object_points,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64),
        coefficients,
    )
    projected_points = projected.reshape(-1, 2)
    if not np.isfinite(projected_points).all():
        raise ValueError("distortion projection contains NaN or Inf")
    displacement = np.linalg.norm(
        projected_points - object_points[:, :2],
        axis=1,
    )
    return float(np.max(displacement) / radius)


class CalibrationQualityChecker:
    """Validate stereo calibration output and assign a consistent grade."""

    def __init__(
        self,
        config: Any = None,
        *,
        settings: CalibrationQualitySettings | None = None,
    ) -> None:
        if config is not None and settings is not None:
            raise ValueError("Provide config or settings, not both")
        self.settings = settings or CalibrationQualitySettings.from_config(config)

    def check(self, calib_result: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(calib_result, Mapping):
            raise TypeError("calib_result must be a mapping")

        settings = self.settings
        issues: list[str] = []
        critical_issues: list[str] = []
        rms = _finite_metric(calib_result, "rms_error", issues, critical_issues)
        rms_left = _finite_metric(calib_result, "rms_left", issues, critical_issues)
        rms_right = _finite_metric(calib_result, "rms_right", issues, critical_issues)
        baseline = _finite_metric(calib_result, "baseline", issues, critical_issues)

        if rms is not None:
            if rms > settings.rms_warn_px:
                message = (
                    f"Stereo RMS is too high: {rms:.3f}px "
                    f"(maximum {settings.rms_warn_px:.3f}px)"
                )
                issues.append(message)
                critical_issues.append(message)
            elif rms > settings.rms_good_px:
                issues.append(
                    f"Stereo RMS is elevated: {rms:.3f}px "
                    f"(recommended <= {settings.rms_good_px:.3f}px)"
                )

        if rms_left is not None and rms_right is not None:
            difference = abs(rms_left - rms_right)
            if difference > settings.rms_balance_max_delta_px:
                issues.append(
                    f"Left/right RMS imbalance is {difference:.3f}px "
                    f"(maximum {settings.rms_balance_max_delta_px:.3f}px)"
                )

        q_value = calib_result.get("Q")
        if q_value is None:
            message = "Q matrix is missing"
            issues.append(message)
            critical_issues.append(message)
        else:
            try:
                q_matrix = np.asarray(q_value, dtype=np.float64)
            except (TypeError, ValueError, OverflowError):
                q_matrix = np.empty((0, 0), dtype=np.float64)
            if q_matrix.shape != (4, 4):
                message = f"Q matrix must have shape (4, 4), got {q_matrix.shape}"
                issues.append(message)
                critical_issues.append(message)
            elif not np.isfinite(q_matrix).all():
                message = "Q matrix contains NaN or Inf"
                issues.append(message)
                critical_issues.append(message)
            elif abs(float(q_matrix[3, 2])) <= settings.q_baseline_epsilon:
                message = "Q matrix baseline term is too close to zero"
                issues.append(message)
                critical_issues.append(message)

        for side in ("dist_coeffs_left", "dist_coeffs_right"):
            distortion = calib_result.get(side)
            if distortion is None:
                message = f"{side} is missing"
                issues.append(message)
                critical_issues.append(message)
                continue
            try:
                coefficients = np.asarray(distortion, dtype=np.float64).reshape(-1)
            except (TypeError, ValueError, OverflowError):
                coefficients = np.array([], dtype=np.float64)
            if coefficients.size == 0:
                message = f"{side} must contain numeric coefficients"
                issues.append(message)
                critical_issues.append(message)
            elif not np.isfinite(coefficients).all():
                message = f"{side} contains NaN or Inf"
                issues.append(message)
                critical_issues.append(message)
            else:
                try:
                    relative_displacement = _distortion_relative_displacement(
                        coefficients,
                        settings.distortion_probe_radius_normalized,
                    )
                except (cv2.error, ValueError, TypeError) as exc:
                    message = f"{side} cannot be evaluated: {exc}"
                    issues.append(message)
                    critical_issues.append(message)
                else:
                    if (
                        relative_displacement
                        > settings.distortion_relative_displacement_max
                    ):
                        issues.append(
                            f"{side} changes points by "
                            f"{relative_displacement:.1%} at normalized radius "
                            f"{settings.distortion_probe_radius_normalized:.3f}"
                        )

        if baseline is not None:
            if baseline <= settings.baseline_min_m:
                message = (
                    f"Baseline {baseline:.6f}m is not greater than "
                    f"{settings.baseline_min_m:.6f}m"
                )
                issues.append(message)
                critical_issues.append(message)
            elif baseline > settings.baseline_max_m:
                issues.append(
                    f"Baseline {baseline:.3f}m exceeds "
                    f"{settings.baseline_max_m:.3f}m; verify units"
                )

        if critical_issues:
            grade = "FAIL"
        elif issues:
            grade = "WARN"
        elif rms is not None and rms <= settings.rms_excellent_px:
            grade = "EXCELLENT"
        else:
            grade = "GOOD"
        passed = grade in {"EXCELLENT", "GOOD"}
        report = {
            "grade": grade,
            "rms": _rounded(rms),
            "rms_left": _rounded(rms_left),
            "rms_right": _rounded(rms_right),
            "baseline_m": _rounded(baseline),
            "issues": issues,
            "critical_issue_count": len(critical_issues),
            "passed": passed,
        }
        if passed:
            logger.info(
                "Calibration quality %s: RMS=%s px, baseline=%s m",
                grade,
                report["rms"],
                report["baseline_m"],
            )
        else:
            logger.warning(
                "Calibration quality %s: %s issue(s)",
                grade,
                len(issues),
            )
        return report


def _failed_report(report: dict[str, Any], message: str) -> dict[str, Any]:
    failed = dict(report)
    failed["issues"] = [*report.get("issues", []), message]
    failed["critical_issue_count"] = int(report.get("critical_issue_count", 0)) + 1
    failed["grade"] = "FAIL"
    failed["passed"] = False
    return failed


def _smoke_failure(
    message: str,
    *,
    collected: int,
    quality_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "success": False,
        "quality_report": quality_report or {},
        "num_pairs_used": collected,
        "message": message,
    }


def run_calibration_smoke_test(
    pattern_size: tuple[int, int] | None = None,
    num_images: int | None = None,
    image_size: tuple[int, int] | None = None,
    *,
    config: Any = None,
) -> dict[str, Any]:
    """Run synthetic acquisition, calibration, quality, and persistence checks."""
    from yolov8.vision.camera_calibration import CameraCalibrator

    synthetic_settings = SyntheticCalibrationSettings.from_config(config)
    generator = SyntheticChessboardGenerator(
        pattern_size=pattern_size,
        num_images=num_images,
        image_size=image_size,
        settings=synthetic_settings,
    )
    left_images, right_images = generator.generate_pairs()
    calibrator = CameraCalibrator(
        pattern_size=generator.pattern_size,
        square_size=generator.square_size_m,
    )
    collected = 0
    try:
        for left_image, right_image in zip(left_images, right_images, strict=True):
            left_bgr = cv2.cvtColor(left_image, cv2.COLOR_GRAY2BGR)
            right_bgr = cv2.cvtColor(right_image, cv2.COLOR_GRAY2BGR)
            if calibrator.add_calibration_image(left_bgr, right_bgr):
                collected += 1
    except Exception as exc:
        return _smoke_failure(
            f"Calibration image collection failed: {exc}",
            collected=collected,
        )

    if collected < synthetic_settings.minimum_pairs:
        return _smoke_failure(
            f"Only {collected} valid pair(s); "
            f"{synthetic_settings.minimum_pairs} required",
            collected=collected,
        )

    try:
        calibration = calibrator.calibrate_stereo(
            image_size=generator.image_size,
        )
    except Exception as exc:
        return _smoke_failure(
            f"Stereo calibration failed: {exc}",
            collected=collected,
        )

    quality_report = CalibrationQualityChecker(config).check(calibration)
    try:
        with tempfile.TemporaryDirectory() as temporary_directory:
            save_path = Path(temporary_directory) / "test_calibration"
            calibrator.save_calibration(str(save_path))
            loaded = CameraCalibrator.load_calibration(f"{save_path}.npz")
            original_q = calibration.get("Q")
            loaded_q = loaded.get("Q")
            q_matches = (
                original_q is not None
                and loaded_q is not None
                and np.asarray(original_q).shape == (4, 4)
                and np.asarray(loaded_q).shape == (4, 4)
                and np.allclose(
                    original_q,
                    loaded_q,
                    atol=synthetic_settings.persistence_atol,
                )
            )
    except Exception as exc:
        quality_report = _failed_report(
            quality_report,
            f"Calibration persistence failed: {exc}",
        )
    else:
        if not q_matches:
            quality_report = _failed_report(
                quality_report,
                "Q matrix changed during calibration persistence",
            )

    success = bool(quality_report["passed"])
    message = (
        f"Synthetic calibration {'passed' if success else 'failed'}: "
        f"grade={quality_report['grade']}, RMS={quality_report['rms']}px, "
        f"pairs={collected}/{generator.num_images}"
    )
    logger.info(message)
    return {
        "success": success,
        "quality_report": quality_report,
        "num_pairs_used": collected,
        "message": message,
    }


__all__ = [
    "CalibrationQualityChecker",
    "SyntheticChessboardGenerator",
    "run_calibration_smoke_test",
]
