from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from yolov8.gui.widgets.dataset_page_workers_split import (
    _DedupRemovalThread,
    _DedupRestoreThread,
    _DeduplicationThread,
    _SplitMergeThread,
)


def _write_image(path: Path, value: int = 80) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((32, 32, 3), value, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def _write_pair(root: Path, name: str, *, with_label: bool = True) -> Path:
    image = root / "train" / "images" / f"{name}.jpg"
    label = root / "train" / "labels" / f"{name}.txt"
    _write_image(image)
    if with_label:
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    return image


def test_dataset_merge_worker_emits_success_only_for_complete_output(qtbot, tmp_path) -> None:
    del qtbot
    source_a = tmp_path / "a"
    source_b = tmp_path / "b"
    _write_pair(source_a, "a")
    _write_pair(source_b, "b", with_label=False)
    output = tmp_path / "merged"
    errors: list[str] = []
    successes: list[bool] = []
    worker = _SplitMergeThread(
        "merge",
        str(source_a),
        str(source_b),
        str(output),
        0.8,
        0.1,
        0.1,
    )
    worker.error_occurred.connect(errors.append)
    worker.finished_ok.connect(lambda: successes.append(True))

    worker.run()

    assert errors
    assert not successes
    assert not output.exists()

    _write_pair(source_b, "b")
    errors.clear()
    logs: list[str] = []
    worker = _SplitMergeThread(
        "merge",
        str(source_a),
        str(source_b),
        str(output),
        0.8,
        0.1,
        0.1,
    )
    worker.error_occurred.connect(errors.append)
    worker.finished_ok.connect(lambda: successes.append(True))
    worker.log_msg.connect(logs.append)
    worker.run()
    assert not errors
    assert successes == [True]
    assert any("train: 2" in message for message in logs)
    assert (output / "train" / "images" / "a" / "a.jpg").is_file()


def test_dataset_dedup_workers_propagate_failure_scan_and_quarantine(qtbot, tmp_path) -> None:
    del qtbot
    images = tmp_path / "images"
    broken = images / "broken.jpg"
    broken.parent.mkdir(parents=True)
    broken.write_bytes(b"broken")
    errors: list[str] = []
    groups: list[list] = []
    scan = _DeduplicationThread(str(images), 0)
    scan.error_occurred.connect(errors.append)
    scan.finished_ok.connect(groups.extend)
    scan.run()
    assert errors
    assert not groups

    broken.unlink()
    keep = images / "keep.jpg"
    duplicate = images / "duplicate.jpg"
    _write_image(keep)
    _write_image(duplicate)
    progress: list[int] = []
    scan = _DeduplicationThread(str(images), 0)
    scan.error_occurred.connect(errors.append)
    scan.finished_ok.connect(groups.extend)
    scan.progress.connect(progress.append)
    scan.run()
    assert len(groups) == 1
    assert progress[-1] == 100

    label = duplicate.with_suffix(".txt")
    label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    removal_results: list[dict] = []
    removal_errors: list[str] = []
    removal = _DedupRemovalThread(str(images), [str(duplicate)])
    removal.finished_ok.connect(removal_results.append)
    removal.error_occurred.connect(removal_errors.append)
    removal.run()
    assert not removal_errors
    assert removal_results[0]["quarantined_images"] == 1
    assert removal_results[0]["quarantined_labels"] == 1
    assert not duplicate.exists()
    assert not label.exists()

    restore_results: list[dict] = []
    restore_errors: list[str] = []
    restore = _DedupRestoreThread(
        str(images),
        removal_results[0]["quarantine_dir"],
    )
    restore.finished_ok.connect(restore_results.append)
    restore.error_occurred.connect(restore_errors.append)
    restore.run()
    assert not restore_errors
    assert restore_results[0]["restored_images"] == 1
    assert restore_results[0]["restored_labels"] == 1
    assert duplicate.is_file()
    assert label.is_file()
