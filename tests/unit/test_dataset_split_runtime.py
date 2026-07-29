from __future__ import annotations

import errno
import json
import os
import random
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    ROOT / "config.yaml",
    ROOT / "config.example.yaml",
    ROOT / "config.yaml.stable",
    ROOT / "yolov8" / "config.yaml",
    ROOT / "yolov8" / "config" / "default_config.yaml",
)


class _Recorder:
    def __init__(self) -> None:
        self.info_messages: list[str] = []
        self.error_messages: list[str] = []

    @staticmethod
    def _format(message: str, args: tuple[object, ...]) -> str:
        return message % args if args else message

    def info(self, message: str, *args: object) -> None:
        self.info_messages.append(self._format(message, args))

    def error(self, message: str, *args: object) -> None:
        self.error_messages.append(self._format(message, args))


def _config(**overrides: object) -> dict[str, object]:
    return {"data_split": overrides}


def _make_dataset(root: Path, count: int, *, nested: bool = False) -> tuple[Path, Path]:
    images = root / "images"
    labels = root / "labels"
    for index in range(count):
        relative = Path("camera") / f"item_{index}" if nested else Path(f"item_{index}")
        image = (images / relative).with_suffix(".jpg")
        label = (labels / relative).with_suffix(".txt")
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(f"image-{index}".encode())
        label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    return images, labels


def test_dataset_split_config_is_synchronized_and_validated() -> None:
    from yolov8.data.dataset_split_config import DatasetSplitSettings

    blocks = [
        yaml.safe_load(path.read_text(encoding="utf-8"))["data_split"]
        for path in CONFIG_FILES
    ]
    assert all(block == blocks[0] for block in blocks[1:])
    assert DatasetSplitSettings.from_config().label_extension == ".txt"
    with pytest.raises(ValueError, match="must differ"):
        DatasetSplitSettings.from_config(
            _config(
                manifest_filename="same.json",
                report_filename="same.json",
            )
        )
    with pytest.raises(ValueError, match="must be an integer"):
        DatasetSplitSettings.from_config(
            _config(transaction_retry_attempts=1.5)
        )


def test_constructor_has_no_output_side_effect_and_json_is_not_a_label(
    tmp_path: Path,
) -> None:
    from yolov8.data.splitter import DatasetSplitter

    images, labels = _make_dataset(tmp_path, 1)
    (labels / "item_0.json").write_text("{}", encoding="utf-8")
    (images / "upper.jpg").write_bytes(b"upper")
    (labels / "upper.TXT").write_text(
        "0 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )
    output = tmp_path / "output"
    splitter = DatasetSplitter(str(images), str(labels), str(output))

    assert not output.exists()
    matched, unmatched_images, unmatched_labels = splitter.load_and_match_files()
    assert matched == [
        ("item_0", "item_0.jpg", "item_0.txt"),
        ("upper", "upper.jpg", "upper.TXT"),
    ]
    assert unmatched_images == []
    assert unmatched_labels == []


def test_split_is_deterministic_nested_disjoint_and_zero_rate_stays_empty(
    tmp_path: Path,
) -> None:
    from yolov8.data.splitter import DatasetSplitter

    images, labels = _make_dataset(tmp_path, 10, nested=True)
    output = tmp_path / "output"
    random.seed(917)
    state = random.getstate()
    result = DatasetSplitter(str(images), str(labels), str(output)).split_dataset(
        0.8,
        0.2,
        0.0,
        random_seed=7,
    )

    assert result["success"] is True
    assert result["split_counts"] == {"train": 8, "val": 2, "test": 0}
    assert random.getstate() == state
    assert not list((output / "test" / "images").rglob("*.jpg"))
    manifest = json.loads(
        (output / "split_manifest.json").read_text(encoding="utf-8")
    )
    assignments = {
        split: {record["key"] for record in manifest["artifacts"] if record["split"] == split}
        for split in ("train", "val", "test")
    }
    assert assignments["train"].isdisjoint(assignments["val"])
    assert set().union(*assignments.values()) == {
        f"camera/item_{index}" for index in range(10)
    }
    assert (output / "train" / "images" / "camera").is_dir()
    assert all(record["image_sha256"] for record in manifest["artifacts"])
    assert all(record["label_sha256"] for record in manifest["artifacts"])


def test_split_normalizes_label_output_to_the_image_relative_stem(
    tmp_path: Path,
) -> None:
    from yolov8.data.splitter import DatasetSplitter

    image = tmp_path / "images" / "Camera" / "Frame.JPG"
    label = tmp_path / "labels" / "camera" / "frame.TXT"
    image.parent.mkdir(parents=True)
    label.parent.mkdir(parents=True)
    image.write_bytes(b"image")
    label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    output = tmp_path / "output"

    result = DatasetSplitter(
        str(tmp_path / "images"),
        str(tmp_path / "labels"),
        str(output),
    ).split_dataset(1.0, 0.0, 0.0)

    assert result["success"] is True
    manifest = json.loads(
        (output / "split_manifest.json").read_text(encoding="utf-8")
    )
    record = manifest["artifacts"][0]
    assert record["image_output"] == "train/images/Camera/Frame.JPG"
    assert record["label_output"] == "train/labels/Camera/Frame.txt"
    assert (output / "train" / "labels" / "Camera" / "Frame.txt").is_file()


def test_cancellation_is_checked_between_source_hashes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from yolov8.data import dataset_split_index as index_module
    from yolov8.data.splitter import DatasetSplitter

    images, labels = _make_dataset(tmp_path, 3)
    original_hash = index_module.hash_file
    hash_calls = 0

    def counted_hash(path: Path) -> str:
        nonlocal hash_calls
        hash_calls += 1
        return original_hash(path)

    monkeypatch.setattr(index_module, "hash_file", counted_hash)
    result = DatasetSplitter(
        str(images),
        str(labels),
        str(tmp_path / "output"),
    ).split_dataset(
        1.0,
        0.0,
        0.0,
        should_cancel=lambda: hash_calls >= 1,
    )

    assert result["success"] is False
    assert "cancelled" in result["error"]
    assert hash_calls == 1
    assert not (tmp_path / "output").exists()


def test_split_reports_index_and_materialize_progress(tmp_path: Path) -> None:
    from yolov8.data.splitter import DatasetSplitter

    images, labels = _make_dataset(tmp_path, 2)
    events: list[tuple[int, int, str]] = []
    result = DatasetSplitter(
        str(images),
        str(labels),
        str(tmp_path / "output"),
    ).split_dataset(
        1.0,
        0.0,
        0.0,
        progress=lambda current, total, stage: events.append(
            (current, total, stage)
        ),
    )

    assert result["success"] is True
    assert events == [
        (1, 2, "index"),
        (2, 2, "index"),
        (1, 2, "materialize"),
        (2, 2, "materialize"),
    ]


def test_small_or_unmatched_dataset_fails_without_partial_output(
    tmp_path: Path,
) -> None:
    from yolov8.data.splitter import DatasetSplitter

    small_root = tmp_path / "small"
    images, labels = _make_dataset(small_root, 2)
    small_output = small_root / "output"
    small_result = DatasetSplitter(
        str(images), str(labels), str(small_output)
    ).split_dataset(0.8, 0.1, 0.1)
    assert small_result["success"] is False
    assert not small_output.exists()

    unmatched_root = tmp_path / "unmatched"
    images, labels = _make_dataset(unmatched_root, 3)
    (labels / "item_2.txt").unlink()
    unmatched_output = unmatched_root / "output"
    unmatched_result = DatasetSplitter(
        str(images), str(labels), str(unmatched_output)
    ).split_dataset(1.0, 0.0, 0.0)
    assert unmatched_result["success"] is False
    assert unmatched_result["unmatched_images"] == ["item_2"]
    assert not unmatched_output.exists()


def test_source_file_limit_is_enforced_before_hashing_pairs(tmp_path: Path) -> None:
    from yolov8.data.splitter import DatasetSplitter

    images, labels = _make_dataset(tmp_path, 2)
    output = tmp_path / "output"
    result = DatasetSplitter(
        str(images),
        str(labels),
        str(output),
        cfg=_config(max_source_files=1),
    ).split_dataset(1.0, 0.0, 0.0)

    assert result["success"] is False
    assert "source-file limit" in result["error"]
    assert not output.exists()


def test_empty_output_is_accepted_and_identical_run_is_reused(
    tmp_path: Path,
) -> None:
    from yolov8.data.splitter import DatasetSplitter

    images, labels = _make_dataset(tmp_path, 3)
    output = tmp_path / "output"
    output.mkdir()
    first = DatasetSplitter(str(images), str(labels), str(output)).split_dataset(
        1.0, 0.0, 0.0
    )
    report = output / "split_report.json"
    first_mtime = report.stat().st_mtime_ns
    second = DatasetSplitter(str(images), str(labels), str(output)).split_dataset(
        1.0, 0.0, 0.0
    )

    assert first["status"] == "ok"
    assert second["status"] == "unchanged"
    assert second["created_at"] == first["created_at"]
    assert report.stat().st_mtime_ns == first_mtime


def test_same_size_source_and_output_tampering_is_detected(
    tmp_path: Path,
) -> None:
    from yolov8.data.splitter import DatasetSplitter

    images, labels = _make_dataset(tmp_path, 3)
    output = tmp_path / "output"
    first = DatasetSplitter(str(images), str(labels), str(output)).split_dataset(
        1.0, 0.0, 0.0
    )
    assert first["success"] is True

    source = images / "item_0.jpg"
    source_stat = source.stat()
    source.write_bytes(b"changed")
    os.utime(source, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns))
    changed_source = DatasetSplitter(
        str(images), str(labels), str(output)
    ).split_dataset(1.0, 0.0, 0.0)
    assert changed_source["success"] is False
    assert "fingerprint" in changed_source["error"]

    source.write_bytes(b"image-0")
    os.utime(source, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns))
    destination = output / "train" / "images" / "item_1.jpg"
    destination.write_bytes(b"damaged")
    changed_output = DatasetSplitter(
        str(images), str(labels), str(output)
    ).split_dataset(1.0, 0.0, 0.0)
    assert changed_output["success"] is False
    assert "content changed" in changed_output["error"]


def test_overwrite_atomically_removes_stale_output(tmp_path: Path) -> None:
    from yolov8.data.splitter import DatasetSplitter

    images, labels = _make_dataset(tmp_path, 3)
    output = tmp_path / "output"
    assert DatasetSplitter(str(images), str(labels), str(output)).split_dataset(
        1.0, 0.0, 0.0
    )["success"]
    (output / "stale.bin").write_bytes(b"stale")
    _make_dataset(tmp_path, 4)

    blocked = DatasetSplitter(str(images), str(labels), str(output)).split_dataset(
        1.0, 0.0, 0.0
    )
    replaced = DatasetSplitter(
        str(images),
        str(labels),
        str(output),
        overwrite=True,
    ).split_dataset(1.0, 0.0, 0.0)

    assert blocked["success"] is False
    assert replaced["success"] is True
    assert replaced["matched_pairs"] == 4
    assert not (output / "stale.bin").exists()


def test_output_cannot_contain_source_directories(tmp_path: Path) -> None:
    from yolov8.data.splitter import DatasetSplitter

    output = tmp_path / "dataset"
    images, labels = _make_dataset(output, 1)
    result = DatasetSplitter(str(images), str(labels), str(output)).split_dataset(
        1.0, 0.0, 0.0,
        overwrite=True,
    )
    assert result["success"] is False
    assert "cannot contain one another" in result["error"]
    assert (images / "item_0.jpg").is_file()
    assert (labels / "item_0.txt").is_file()


def test_cancellation_leaves_no_partial_output(tmp_path: Path) -> None:
    from yolov8.data.splitter import DatasetSplitter

    images, labels = _make_dataset(tmp_path, 3)
    output = tmp_path / "output"
    result = DatasetSplitter(str(images), str(labels), str(output)).split_dataset(
        1.0,
        0.0,
        0.0,
        should_cancel=lambda: True,
    )

    assert result["success"] is False
    assert "cancelled" in result["error"]
    assert not output.exists()
    assert not list(tmp_path.glob(".output.split_*"))


def test_install_failure_restores_existing_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from yolov8.data import dataset_split_store as store_module
    from yolov8.data.splitter import DatasetSplitter

    images, labels = _make_dataset(tmp_path, 1)
    output = tmp_path / "output"
    output.mkdir()
    (output / "sentinel.txt").write_text("old", encoding="utf-8")
    original_replace = store_module.os.replace
    calls = 0

    def fail_install(source: object, destination: object) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected install failure")
        original_replace(source, destination)

    monkeypatch.setattr(store_module.os, "replace", fail_install)
    result = DatasetSplitter(
        str(images),
        str(labels),
        str(output),
        overwrite=True,
    ).split_dataset(1.0, 0.0, 0.0)

    assert result["success"] is False
    assert (output / "sentinel.txt").read_text(encoding="utf-8") == "old"
    assert not list(tmp_path.glob(".output.split_*"))
    assert not list(tmp_path.glob(".output.backup_*"))


def test_transient_windows_replace_error_is_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from yolov8.data import dataset_split_store as store_module
    from yolov8.data.splitter import DatasetSplitter

    images, labels = _make_dataset(tmp_path, 1)
    output = tmp_path / "output"
    original_replace = store_module.os.replace
    calls = 0

    def transient_failure(source: object, destination: object) -> None:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise PermissionError(errno.EACCES, "temporarily locked")
        original_replace(source, destination)

    monkeypatch.setattr(store_module.os, "replace", transient_failure)
    result = DatasetSplitter(str(images), str(labels), str(output)).split_dataset(
        1.0, 0.0, 0.0
    )

    assert result["success"] is True
    assert calls == 3
    assert (output / "train" / "images" / "item_0.jpg").is_file()


def test_failed_rollback_preserves_backup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from yolov8.data import dataset_split_store as store_module
    from yolov8.data.splitter import DatasetSplitter

    images, labels = _make_dataset(tmp_path, 1)
    output = tmp_path / "output"
    output.mkdir()
    (output / "sentinel.txt").write_text("old", encoding="utf-8")
    original_replace = store_module.os.replace
    calls = 0

    def fail_install_and_restore(source: object, destination: object) -> None:
        nonlocal calls
        calls += 1
        if calls in {2, 3}:
            raise OSError(f"injected replace failure {calls}")
        original_replace(source, destination)

    monkeypatch.setattr(store_module.os, "replace", fail_install_and_restore)
    result = DatasetSplitter(
        str(images),
        str(labels),
        str(output),
        overwrite=True,
    ).split_dataset(1.0, 0.0, 0.0)

    backups = list(tmp_path.glob(".output.backup_*"))
    assert result["success"] is False
    assert "backup preserved" in result["error"]
    assert len(backups) == 1
    assert (backups[0] / "sentinel.txt").read_text(encoding="utf-8") == "old"


def test_hardlink_failure_falls_back_to_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from yolov8.data import dataset_split_store as store_module
    from yolov8.data.splitter import DatasetSplitter

    images, labels = _make_dataset(tmp_path, 2)
    calls: list[tuple[object, object]] = []

    def unavailable(source: object, destination: object) -> None:
        calls.append((source, destination))
        raise OSError("hardlinks unavailable")

    monkeypatch.setattr(store_module.os, "link", unavailable)
    result = DatasetSplitter(
        str(images),
        str(labels),
        str(tmp_path / "output"),
        use_hardlinks=True,
    ).split_dataset(1.0, 0.0, 0.0)

    assert result["success"] is True
    assert len(calls) == 4
    assert result["linked_artifacts"] == 0
    assert result["copied_artifacts"] == 4


def test_wrapper_returns_structured_result(tmp_path: Path) -> None:
    from yolov8.data.splitter import split_data

    images, labels = _make_dataset(tmp_path, 1)
    result = split_data(
        str(images),
        str(labels),
        str(tmp_path / "output"),
        1.0,
        0.0,
        0.0,
    )
    assert result["success"] is True
    assert result["split_counts"] == {"train": 1, "val": 0, "test": 0}


def test_gui_worker_reports_missing_labels_without_success(
    qapp,
    tmp_path: Path,
) -> None:
    from yolov8.gui.widgets.dataset_page_workers_split import _SplitMergeThread

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (images / "orphan.jpg").write_bytes(b"image")
    worker = _SplitMergeThread("split", str(tmp_path), "", "", 1.0, 0.0, 0.0)
    errors: list[str] = []
    completed: list[bool] = []
    worker.error_occurred.connect(errors.append)
    worker.finished_ok.connect(lambda: completed.append(True))
    worker.run()

    assert errors
    assert completed == []
    assert not (tmp_path / "_split_output").exists()


def test_gui_worker_uses_core_split_service(qapp, tmp_path: Path) -> None:
    from yolov8.gui.widgets.dataset_page_workers_split import _SplitMergeThread

    _make_dataset(tmp_path, 1)
    worker = _SplitMergeThread("split", str(tmp_path), "", "", 1.0, 0.0, 0.0)
    errors: list[str] = []
    completed: list[bool] = []
    messages: list[str] = []
    progress: list[int] = []
    worker.error_occurred.connect(errors.append)
    worker.finished_ok.connect(lambda: completed.append(True))
    worker.log_msg.connect(messages.append)
    worker.progress.connect(progress.append)
    worker.run()

    output = tmp_path / "_split_output"
    assert errors == []
    assert completed == [True]
    assert (output / "train" / "images" / "item_0.jpg").is_file()
    assert (output / "train" / "labels" / "item_0.txt").is_file()
    assert any("清单文件" in message for message in messages)
    assert progress == [45, 99, 100]


def test_gui_worker_flat_dataset_uses_safe_sibling_output(qapp, tmp_path: Path) -> None:
    from yolov8.gui.widgets.dataset_page_workers_split import _SplitMergeThread

    source = tmp_path / "flat"
    source.mkdir()
    (source / "item.jpg").write_bytes(b"image")
    (source / "item.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )
    worker = _SplitMergeThread("split", str(source), "", "", 1.0, 0.0, 0.0)
    completed: list[bool] = []
    worker.finished_ok.connect(lambda: completed.append(True))
    worker.run()

    output = tmp_path / "flat_split_output"
    assert completed == [True]
    assert (output / "train" / "images" / "item.jpg").is_file()
    assert (source / "item.jpg").is_file()


def test_workflow_split_runner_checks_result_and_reuses_output(tmp_path: Path) -> None:
    from yolov8.core.workflow_dataset_split import WorkflowDatasetSplitRunner

    images, labels = _make_dataset(tmp_path, 1)
    output = tmp_path / "output"
    recorder = _Recorder()
    config = _config(
        enabled=True,
        images_dir=str(images),
        labels_dir=str(labels),
        output_dir=str(output),
        train_rate=1.0,
        val_rate=0.0,
        test_rate=0.0,
    )

    assert WorkflowDatasetSplitRunner(config, recorder).run() is True
    assert WorkflowDatasetSplitRunner(config, recorder).run() is True
    assert any("unchanged" in message for message in recorder.info_messages)

    invalid = _config(
        enabled=True,
        images_dir=str(tmp_path / "missing"),
        labels_dir=str(labels),
        output_dir=str(tmp_path / "invalid-output"),
    )
    assert WorkflowDatasetSplitRunner(invalid, recorder).run() is False
    assert recorder.error_messages
