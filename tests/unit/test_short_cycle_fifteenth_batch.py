from __future__ import annotations

import sys

import cv2
import numpy as np
import pytest


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)


def test_remote_sync_sanitizes_bad_config_and_validates_paths(monkeypatch, tmp_path) -> None:
    from yolov8.data.remote_sync import RemoteSyncEngine

    monkeypatch.setitem(sys.modules, "paramiko", None)
    monkeypatch.setattr("yolov8.data.remote_sync.time.sleep", lambda _seconds: None)
    progress: list[tuple[int, int]] = []

    engine = RemoteSyncEngine(
        host=None,
        port="bad",
        username=None,
        password_or_key=None,
        cfg=DictConfig(
            {
                "remote_sync.timeout_sec": float("nan"),
                "remote_sync.mock_total_size_bytes": -5,
                "remote_sync.mock_chunk_size_bytes": "bad",
                "remote_sync.mock_sleep_sec": float("nan"),
            }
        ),
    )

    assert engine.host == ""
    assert engine.port == 22
    assert engine.username == ""
    assert engine.timeout_sec == 10.0
    assert engine.mock_total_size == 0
    assert engine.mock_chunk_size == 1024 * 1024
    assert engine.mock_sleep_sec == 0.1
    assert engine._is_key_file() is False

    result = engine.pull_dataset("/remote/dataset.zip", str(tmp_path / "downloads"), progress.append)

    assert result["protocol"] == "mock"
    assert progress == []
    with pytest.raises(ValueError, match="remote_path"):
        engine.pull_dataset("", str(tmp_path))
    with pytest.raises(ValueError, match="file name"):
        engine.pull_dataset("/", str(tmp_path))
    with pytest.raises(ValueError, match="local_dir"):
        engine.pull_dataset("/remote/dataset.zip", "")


def test_embedding_helpers_handle_empty_singleton_and_bad_values() -> None:
    from yolov8.data.embedding_visualizer import _extract_features_batch, detect_outliers, reduce_to_2d

    assert _extract_features_batch([]).shape == (0, 0)

    singleton = reduce_to_2d(np.array([1.0, np.nan, np.inf], dtype=np.float32), method="pca")
    one_dimensional = reduce_to_2d(np.array([[1.0], [2.0], [3.0]], dtype=np.float32), method="pca")
    small_outliers = detect_outliers(np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32), contamination=float("nan"))

    assert singleton.shape == (1, 2)
    assert np.all(np.isfinite(singleton))
    assert one_dimensional.shape == (3, 2)
    assert np.all(np.isfinite(one_dimensional))
    assert small_outliers.tolist() == [False, False]


def test_embedding_visualizer_handles_missing_and_single_image_dirs(monkeypatch, tmp_path) -> None:
    from yolov8.data import embedding_visualizer as module

    missing = module.EmbeddingVisualizer(str(tmp_path / "missing"), cfg=DictConfig())
    assert missing.run(method="pca") == {"image_paths": [], "embeddings_2d": [], "outlier_mask": []}

    images = tmp_path / "images"
    images.mkdir()
    cv2.imwrite(str(images / "one.jpg"), np.full((16, 16, 3), 96, dtype=np.uint8))
    monkeypatch.setattr(module, "_try_torch_features", lambda *_args, **_kwargs: None)

    result = module.EmbeddingVisualizer(str(images), cfg=DictConfig()).run(method="pca")

    assert result["image_paths"] == [str(images / "one.jpg")]
    assert result["embeddings_2d"] == [[0.0, 0.0]]
    assert result["outlier_mask"] == [False]
