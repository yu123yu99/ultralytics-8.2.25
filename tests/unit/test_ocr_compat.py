from __future__ import annotations

import numpy as np
import pytest

from yolov8.plugins.ocr_compat import (
    initialization_candidates,
    normalize_ocr_result,
    run_paddle_ocr,
)


def test_initialization_candidates_prefer_paddleocr_v3_device_contract():
    candidates = initialization_candidates(
        lang="en",
        use_angle_cls=True,
        use_gpu=True,
        api_major=3,
    )

    assert candidates[0] == {
        "lang": "en",
        "device": "gpu:0",
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": True,
    }


def test_initialization_candidates_keep_paddleocr_v2_first_for_legacy_runtime():
    candidates = initialization_candidates(
        lang="ch",
        use_angle_cls=False,
        use_gpu=False,
        api_major=2,
    )

    assert candidates[0]["use_gpu"] is False
    assert candidates[0]["show_log"] is False
    assert candidates[-1]["device"] == "cpu"


def test_normalize_ocr_result_supports_paddleocr_v3_payload():
    text, confidence = normalize_ocr_result(
        [
            {
                "res": {
                    "rec_texts": ["YOLO", "2026"],
                    "rec_scores": [0.9, 0.8],
                }
            }
        ]
    )

    assert text == "YOLO 2026"
    assert confidence == pytest.approx(0.85)


def test_normalize_ocr_result_supports_paddleocr_v2_payload():
    text, confidence = normalize_ocr_result(
        [
            [
                [
                    [[0, 0], [10, 0], [10, 10], [0, 10]],
                    ("LEGACY", 0.98),
                ]
            ]
        ]
    )

    assert text == "LEGACY"
    assert confidence == pytest.approx(0.98)


def test_normalize_ocr_result_rejects_invalid_and_nonfinite_entries():
    text, confidence = normalize_ocr_result(
        [{"rec_texts": ["", "bad"], "rec_scores": [0.5, float("nan")]}]
    )

    assert text is None
    assert confidence == 0.0


def test_run_paddle_ocr_uses_v3_predict_options():
    calls = []

    class ModernOCR:
        def predict(self, image, **kwargs):
            calls.append((image, kwargs))
            return [{"rec_texts": ["OK"], "rec_scores": [0.95]}]

    image = np.zeros((8, 8, 3), dtype=np.uint8)

    assert run_paddle_ocr(
        ModernOCR(),
        image,
        use_angle_cls=True,
        api_major=3,
    ) == ("OK", 0.95)
    assert len(calls) == 1
    assert calls[0][0] is image
    assert calls[0][1] == {
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": True,
    }


def test_run_paddle_ocr_uses_v2_ocr_contract():
    calls = []

    class LegacyOCR:
        def ocr(self, image, cls):
            calls.append((image, cls))
            return [[[[[0, 0]], ("OLD", 0.75)]]]

    image = np.zeros((8, 8, 3), dtype=np.uint8)

    assert run_paddle_ocr(
        LegacyOCR(),
        image,
        use_angle_cls=False,
        api_major=2,
    ) == ("OLD", 0.75)
    assert len(calls) == 1
    assert calls[0][0] is image
    assert calls[0][1] is False
