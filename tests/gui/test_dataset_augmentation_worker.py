from __future__ import annotations

from threading import Event

import cv2
import numpy as np

from yolov8.data.dataset_augmenter import DatasetAugmenter
from yolov8.gui.widgets.dataset_page_augment_worker import _AugmentThread
from yolov8.gui.widgets.dataset_page_workers_core import _AugThread


def _sample(root) -> tuple[str, str]:
    images = root / "images"
    labels = root / "labels"
    image = images / "nested" / "sample.jpg"
    label = labels / "nested" / "sample.txt"
    image.parent.mkdir(parents=True)
    label.parent.mkdir(parents=True)
    assert cv2.imwrite(str(image), np.zeros((12, 16, 3), dtype=np.uint8))
    label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    return str(images), str(labels)


def _operations() -> dict[str, bool]:
    return {
        "flip_h": False,
        "flip_v": False,
        "rotate": False,
        "bright": False,
        "hsv": False,
        "noise": False,
        "blur": False,
        "scale": False,
        "cutout": False,
        "mosaic": False,
    }


def test_augmentation_worker_runs_shared_transactional_service(tmp_path) -> None:
    images, labels = _sample(tmp_path)
    output = tmp_path / "generated"
    completed: list[dict] = []
    progress: list[int] = []
    errors: list[str] = []
    worker = _AugmentThread(
        images,
        labels,
        str(output),
        1,
        True,
        _operations(),
    )
    worker.result_ready.connect(completed.append)
    worker.progress.connect(progress.append)
    worker.error_occurred.connect(errors.append)

    worker.run()

    assert completed[0]["success"] is True
    assert progress[-1] == 100
    assert errors == []
    assert (output / "images" / "nested" / "sample_aug0.jpg").is_file()
    assert (output / "labels" / "nested" / "sample_aug0.txt").is_file()
    assert (output / "labels" / "augmentation_manifest.json").is_file()


def test_legacy_augmentation_worker_uses_shared_service(tmp_path) -> None:
    images, labels = _sample(tmp_path)
    completed: list[dict] = []
    errors: list[str] = []
    worker = _AugThread(
        images,
        labels,
        1,
        False,
        cfg={"data_augmentation": {"output_dirname": "legacy_generated"}},
    )
    worker.result_ready.connect(completed.append)
    worker.error_occurred.connect(errors.append)

    worker.run()

    assert completed[0]["success"] is True
    assert errors == []
    assert (
        tmp_path / "legacy_generated" / "images" / "nested" / "sample_aug0.jpg"
    ).is_file()


def test_augmentation_worker_cancels_without_partial_output(
    qtbot, monkeypatch, tmp_path
) -> None:
    images, labels = _sample(tmp_path)
    output = tmp_path / "cancelled"
    entered = Event()
    release = Event()
    original = DatasetAugmenter._apply_operations

    def blocking_apply(self, *args, **kwargs):
        entered.set()
        if not release.wait(timeout=5):
            raise TimeoutError("test augmentation was not released")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DatasetAugmenter, "_apply_operations", blocking_apply)
    cancelled: list[str] = []
    errors: list[str] = []
    worker = _AugmentThread(
        images,
        labels,
        str(output),
        1,
        False,
        _operations(),
    )
    worker.cancelled.connect(cancelled.append)
    worker.error_occurred.connect(errors.append)
    worker.start()
    assert entered.wait(timeout=5)
    worker.requestInterruption()
    release.set()

    assert worker.wait(5000)
    qtbot.waitUntil(lambda: bool(cancelled), timeout=1000)
    assert cancelled == ["数据增强已取消"]
    assert errors == []
    assert not output.exists()
