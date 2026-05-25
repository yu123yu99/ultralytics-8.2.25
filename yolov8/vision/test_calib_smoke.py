#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pytest coverage for synthetic stereo calibration quality checks."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from yolov8.vision.calibration_quality import (
    CalibrationQualityChecker,
    run_calibration_smoke_test,
)


def test_synthetic_calibration_smoke_passes_with_minimum_pairs() -> None:
    result = run_calibration_smoke_test(pattern_size=(9, 6), num_images=10)

    assert result["success"] is True
    assert result["num_pairs_used"] == 10
    assert result["quality_report"]["grade"] in {"EXCELLENT", "GOOD"}
    assert result["quality_report"]["rms"] < 1.0


def test_quality_checker_rejects_missing_q_and_invalid_baseline() -> None:
    checker = CalibrationQualityChecker()
    report = checker.check(
        {
            "rms_error": 0.2,
            "rms_left": 0.2,
            "rms_right": 0.2,
            "Q": None,
            "dist_coeffs_left": np.zeros(5),
            "dist_coeffs_right": np.zeros(5),
            "baseline": 0.0,
        }
    )

    assert report["passed"] is False
    assert report["grade"] == "FAIL"
    assert len(report["issues"]) >= 2


def main() -> int:
    test_synthetic_calibration_smoke_passes_with_minimum_pairs()
    test_quality_checker_rejects_missing_q_and_invalid_baseline()
    print("[PASS] Synthetic calibration smoke checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
