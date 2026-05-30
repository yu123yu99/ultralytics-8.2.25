from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)


def test_canary_config_sanitizes_bad_numeric_and_boolean_values() -> None:
    from yolov8.deployment.canary_deployer import CanaryConfig

    config = CanaryConfig.from_config(
        DictConfig(
            {
                "canary.traffic_pct": 250.0,
                "canary.eval_window_frames": 0,
                "canary.eval_window_sec": float("nan"),
                "canary.min_conf_delta": -999.0,
                "canary.auto_promote": "false",
                "canary.auto_rollback": "off",
            }
        )
    )

    assert config.canary_traffic_pct == 100.0
    assert config.eval_window_frames == 1
    assert config.eval_window_sec == 300.0
    assert config.min_conf_delta == -100.0
    assert config.auto_promote_on_pass is False
    assert config.auto_rollback_on_fail is False


def test_canary_deployer_ignores_nonfinite_confidence_samples() -> None:
    from yolov8.deployment.canary_deployer import CanaryDeployer, CanaryStatus

    deployer = CanaryDeployer(
        DictConfig(
            {
                "canary.traffic_pct": "bad",
                "canary.auto_promote": False,
                "canary.auto_rollback": False,
            }
        )
    )
    deployer._status = CanaryStatus.RUNNING

    deployer.record_frame(stable_conf=float("nan"), canary_conf="bad")
    deployer.record_frame(stable_conf=0.8, canary_conf=0.82)
    status = deployer.get_status()

    assert status["stable_frames"] == 1
    assert status["canary_frames"] == 1
    assert status["stable_conf"] == 0.8
    assert status["canary_conf"] == 0.82


def test_data_anonymizer_accepts_bbox_key_reversed_coords_and_nested_output(tmp_path) -> None:
    from yolov8.data.anonymizer import DataAnonymizer

    image = np.zeros((48, 48, 3), dtype=np.uint8)
    image[6:42, 6:42] = np.indices((36, 36)).sum(axis=0)[:, :, None] * 3
    image_path = tmp_path / "frame.jpg"
    output_path = tmp_path / "nested" / "redacted.jpg"
    cv2.imwrite(str(image_path), image)

    anonymizer = DataAnonymizer(target_classes=["0", "bad"])
    ok = anonymizer.anonymize_image(
        str(image_path),
        [{"cls": "0", "bbox": [40.5, 40.5, 5.2, 5.2]}],
        str(output_path),
    )

    redacted = cv2.imread(str(output_path))

    assert anonymizer.target_classes == [0]
    assert ok is True
    assert redacted is not None
    assert not np.array_equal(redacted[6:42, 6:42], image[6:42, 6:42])


def test_data_anonymizer_reports_write_and_batch_failures(monkeypatch, tmp_path) -> None:
    from yolov8.data import anonymizer as module

    image = np.full((24, 24, 3), 128, dtype=np.uint8)
    image_path = tmp_path / "frame.jpg"
    cv2.imwrite(str(image_path), image)

    anonymizer = module.DataAnonymizer(target_classes=[0])
    monkeypatch.setattr(module.cv2, "imwrite", lambda *_args, **_kwargs: False)

    assert anonymizer.anonymize_image(
        str(image_path),
        [{"cls": 0, "box": [2, 2, 20, 20]}],
        str(tmp_path / "out.jpg"),
    ) is False
    assert anonymizer.batch_process(str(tmp_path / "missing"), model=lambda *_args, **_kwargs: []) == {
        "processed": 0,
        "failed": 0,
        "total": 0,
    }

    calls = []

    def broken_model(*_args, **_kwargs):
        calls.append(True)
        raise RuntimeError("model unavailable")

    result = anonymizer.batch_process(str(tmp_path), model=broken_model)

    assert calls
    assert result == {"processed": 0, "failed": 1, "total": 1}
