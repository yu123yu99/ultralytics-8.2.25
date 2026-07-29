import os
from pathlib import Path

import numpy as np
import pytest

from yolov8.core import synthetic_augmentor as module
from yolov8.utils.common import staged_artifact_transaction as transaction_module
from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings


def _augmentor():
    augmentor = object.__new__(module.SyntheticAugmentor)
    augmentor._filesystem_retry_settings = FilesystemRetrySettings(2, 0)
    return augmentor


def test_save_labels_rejects_mismatched_pairs_without_partial_file(tmp_path) -> None:
    label_path = tmp_path / "sample.txt"

    with pytest.raises(ValueError, match="does not match"):
        _augmentor()._save_labels(
            label_path,
            [[0.5, 0.5, 0.2, 0.2], [0.4, 0.4, 0.1, 0.1]],
            [0],
        )

    assert not label_path.exists()
    assert list(tmp_path.glob(".*.tmp")) == []


def test_save_variant_rolls_back_image_when_label_save_fails(tmp_path, monkeypatch) -> None:
    image_path = tmp_path / "sample.jpg"
    label_path = tmp_path / "sample.txt"

    def fake_imwrite(path: str, image, options) -> bool:
        Path(path).write_bytes(b"encoded")
        return True

    monkeypatch.setattr(module.cv2, "imwrite", fake_imwrite)
    augmentor = _augmentor()
    monkeypatch.setattr(
        augmentor,
        "_save_labels",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("label disk full")),
    )

    with pytest.raises(OSError, match="label disk full"):
        augmentor._save_variant(
            image_path,
            label_path,
            np.zeros((4, 4, 3), dtype=np.uint8),
            [[0.5, 0.5, 0.2, 0.2]],
            [0],
        )

    assert not image_path.exists()
    assert not label_path.exists()
    assert list(tmp_path.glob(".*.jpg")) == []


def test_save_variant_rejects_failed_image_encoding_before_label_write(tmp_path, monkeypatch) -> None:
    image_path = tmp_path / "sample.jpg"
    label_path = tmp_path / "sample.txt"
    label_called = False

    monkeypatch.setattr(module.cv2, "imwrite", lambda *args, **kwargs: False)
    augmentor = _augmentor()

    def fake_save_labels(*args, **kwargs):
        nonlocal label_called
        label_called = True

    monkeypatch.setattr(augmentor, "_save_labels", fake_save_labels)

    with pytest.raises(OSError, match="failed to encode"):
        augmentor._save_variant(
            image_path,
            label_path,
            np.zeros((4, 4, 3), dtype=np.uint8),
            [],
            [],
        )

    assert label_called is False
    assert not image_path.exists()
    assert not label_path.exists()


def test_save_variant_preserves_existing_pair_when_label_staging_fails(
    tmp_path,
    monkeypatch,
) -> None:
    image_path = tmp_path / "sample.jpg"
    label_path = tmp_path / "sample.txt"
    image_path.write_bytes(b"old-image")
    label_path.write_text("old-label", encoding="utf-8")

    def fake_imwrite(path: str, _image, _options) -> bool:
        Path(path).write_bytes(b"new-image")
        return True

    augmentor = _augmentor()
    monkeypatch.setattr(module.cv2, "imwrite", fake_imwrite)
    monkeypatch.setattr(
        augmentor,
        "_save_labels",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            OSError("label staging failed")
        ),
    )

    with pytest.raises(OSError, match="label staging failed"):
        augmentor._save_variant(
            image_path,
            label_path,
            np.zeros((4, 4, 3), dtype=np.uint8),
            [],
            [],
        )

    assert image_path.read_bytes() == b"old-image"
    assert label_path.read_text(encoding="utf-8") == "old-label"


def test_save_variant_retries_transient_sharing_conflict(
    tmp_path,
    monkeypatch,
) -> None:
    image_path = tmp_path / "sample.jpg"
    label_path = tmp_path / "sample.txt"
    real_replace = os.replace
    attempts = 0

    def fake_imwrite(path: str, _image, _options) -> bool:
        Path(path).write_bytes(b"new-image")
        return True

    def transient_replace(source, destination):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("simulated sharing conflict")
        return real_replace(source, destination)

    monkeypatch.setattr(module.cv2, "imwrite", fake_imwrite)
    monkeypatch.setattr(
        transaction_module.os,
        "replace",
        transient_replace,
    )

    _augmentor()._save_variant(
        image_path,
        label_path,
        np.zeros((4, 4, 3), dtype=np.uint8),
        [[0.5, 0.5, 0.2, 0.2]],
        [0],
    )

    assert attempts == 4
    assert image_path.read_bytes() == b"new-image"
    assert label_path.read_text(encoding="utf-8").startswith("0 ")
