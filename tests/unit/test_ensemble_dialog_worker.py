from __future__ import annotations

import cv2
import numpy as np

from yolov8.gui.dialogs.ensemble_dialog_worker import EnsembleInferenceThread


class _Predictor:
    def __init__(self, *, fail=False, close_fail=False):
        self.fail = fail
        self.close_fail = close_fail
        self.calls = []
        self.closed = False

    def predict_hybrid(self, image, **kwargs):
        self.calls.append((image.copy(), dict(kwargs)))
        if self.fail:
            raise RuntimeError("prediction failed")
        return [
            {
                "bbox": [2.0, 3.0, 20.0, 22.0],
                "conf": 0.9,
                "cls": 1,
                "model_origin": -1,
            }
        ]

    def shutdown(self):
        self.closed = True
        if self.close_fail:
            raise RuntimeError("close failed")


def _image_file(tmp_path):
    path = tmp_path / "image.png"
    assert cv2.imwrite(str(path), np.zeros((40, 60, 3), dtype=np.uint8))
    return path


def test_worker_emits_owned_qimage_and_always_closes_predictor(tmp_path):
    image_path = _image_file(tmp_path)
    predictor = _Predictor()
    created = []

    def factory(paths, **kwargs):
        created.append((tuple(paths), kwargs))
        return predictor

    thread = EnsembleInferenceThread(
        ["a.pt", "b.pt"],
        str(image_path),
        0.45,
        0.2,
        "blending",
        predictor_factory=factory,
    )
    emitted = []
    errors = []
    thread.result_ready.connect(lambda image, results: emitted.append((image, results)))
    thread.error_occurred.connect(errors.append)
    thread.run()

    assert errors == []
    assert len(emitted) == 1
    image, results = emitted[0]
    assert image.width() == 60 and image.height() == 40
    assert image.isNull() is False
    assert results[0]["cls"] == 1
    assert predictor.closed is True
    assert created == [(('a.pt', 'b.pt'), {"fusion_method": "blending"})]
    assert predictor.calls[0][1]["iou_threshold"] == 0.45


def test_worker_reports_read_prediction_and_release_errors(tmp_path):
    missing_errors = []
    missing = EnsembleInferenceThread(
        ["a.pt", "b.pt"],
        str(tmp_path / "missing.png"),
        0.5,
        0.25,
        "stacking",
    )
    missing.error_occurred.connect(missing_errors.append)
    missing.run()
    assert missing_errors
    assert "missing.png" in missing_errors[0]

    image_path = _image_file(tmp_path)
    predictor = _Predictor(fail=True, close_fail=True)
    errors = []
    failed = EnsembleInferenceThread(
        ["a.pt", "b.pt"],
        str(image_path),
        0.5,
        0.25,
        "stacking",
        predictor_factory=lambda *_args, **_kwargs: predictor,
    )
    failed.error_occurred.connect(errors.append)
    failed.run()
    assert any("prediction failed" in message for message in errors)
    assert any("释放集成模型失败" in message for message in errors)
    assert predictor.closed is True
