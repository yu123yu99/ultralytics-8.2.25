from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def _vlm_manager_with_backend(backend):
    from yolov8.vlm.vlm_manager import VLMManager

    manager = object.__new__(VLMManager)
    manager.backend = backend
    manager.logger = SimpleNamespace(
        debug=lambda *_args, **_kwargs: None,
        error=lambda *_args, **_kwargs: None,
        info=lambda *_args, **_kwargs: None,
        warning=lambda *_args, **_kwargs: None,
    )
    return manager


def test_vlm_manager_batch_validates_inputs_and_backend_contract() -> None:
    class Backend:
        def __init__(self, responses):
            self.responses = responses
            self.calls = []

        def analyze_batch(self, images, prompts):
            self.calls.append((images, prompts))
            return self.responses

    backend = Backend([b"first", {"ok": True}])
    manager = _vlm_manager_with_backend(backend)

    result = manager.analyze_batch(
        [Path("a.jpg"), "b.jpg"],
        ["inspect", "audit"],
    )

    assert result == ["first", '{"ok": true}']
    assert backend.calls == [(["a.jpg", "b.jpg"], ["inspect", "audit"])]

    with pytest.raises(ValueError, match="images"):
        manager.analyze_batch("a.jpg", ["inspect"])
    with pytest.raises(ValueError, match="prompts"):
        manager.analyze_batch(["a.jpg"], "inspect")
    with pytest.raises(ValueError, match="same length"):
        manager.analyze_batch(["a.jpg"], ["inspect", "audit"])
    with pytest.raises(ValueError, match="prompt"):
        manager.analyze_batch(["a.jpg"], [" "])

    with pytest.raises(RuntimeError, match="non-list"):
        _vlm_manager_with_backend(Backend("not-a-list")).analyze_batch(
            ["a.jpg"],
            ["inspect"],
        )
    with pytest.raises(RuntimeError, match="1 responses for 2 requests"):
        _vlm_manager_with_backend(Backend(["one"])).analyze_batch(
            ["a.jpg", "b.jpg"],
            ["inspect", "audit"],
        )
    with pytest.raises(RuntimeError, match=r"batch result\[0\]"):
        _vlm_manager_with_backend(Backend([None])).analyze_batch(
            ["a.jpg"],
            ["inspect"],
        )


def test_stereo_depth_uses_configured_projection_and_safe_distance() -> None:
    from yolov8.vision.stereo_depth import StereoDepthEstimator

    estimator = StereoDepthEstimator(
        {
            "algorithm": "bm",
            "num_disparities": 16,
            "block_size": 9,
            "baseline_m": 0.2,
            "focal_length_px": 100.0,
            "fx": 100.0,
            "fy": 200.0,
            "cx": 0.0,
            "cy": 0.0,
            "max_depth_m": 6.0,
        }
    )

    disparity = np.array([[0.0, 4.0], [2.0, -1.0]], dtype=np.float32)
    depth = estimator.compute_depth(disparity)
    cloud = estimator.generate_point_cloud(
        depth,
        np.full((2, 2, 3), 255, dtype=np.uint8),
    )

    np.testing.assert_allclose(depth, [[0.0, 5.0], [10.0, 0.0]])
    assert cloud.shape == (1, 6)
    np.testing.assert_allclose(cloud[0, :3], [0.05, 0.0, 5.0])
    np.testing.assert_allclose(cloud[0, 3:], [1.0, 1.0, 1.0])

    assert estimator.measure_distance(1, 0, depth) == 5.0
    assert estimator.measure_distance("bad", 0, depth) == 0.0
    assert estimator.measure_distance(0, 0, None) == 0.0
    assert estimator.measure_distance(0, 0, np.array([np.nan])) == 0.0

    depth[0, 1] = np.nan
    assert estimator.measure_distance(1, 0, depth) == 0.0
