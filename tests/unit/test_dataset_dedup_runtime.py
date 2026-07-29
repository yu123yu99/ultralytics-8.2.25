from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from yolov8.data.dataset_dedup_config import DatasetDedupSettings
from yolov8.data.dataset_dedup_store import DatasetDedupStore
from yolov8.data.deduplicator import Deduplicator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATHS = (
    PROJECT_ROOT / "config.yaml",
    PROJECT_ROOT / "config.example.yaml",
    PROJECT_ROOT / "config.yaml.stable",
    PROJECT_ROOT / "yolov8" / "config.yaml",
    PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
)


def _write_image(path: Path, *, width: int = 32, height: int = 32, value: int = 80) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((height, width, 3), value, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def _cfg(**values) -> dict:
    return {"data": {"deduplicate": values}}


def test_dataset_dedup_config_blocks_are_synchronized_and_names_are_safe() -> None:
    blocks = [
        yaml.safe_load(path.read_text(encoding="utf-8"))["data"]["deduplicate"]
        for path in CONFIG_PATHS
    ]
    assert all(block == blocks[0] for block in blocks[1:])
    for invalid in ("..", "NUL.json", "bad:name.json", "trailing."):
        with pytest.raises(ValueError, match="safe filename"):
            DatasetDedupSettings.from_config(
                {"data": {"deduplicate": {"quarantine_manifest_filename": invalid}}}
            )


def test_dataset_dedup_reports_unreadable_images_strictly_or_partially(tmp_path) -> None:
    images = tmp_path / "images"
    _write_image(images / "valid.jpg")
    broken = images / "broken.jpg"
    broken.write_bytes(b"not-an-image")

    strict = Deduplicator(str(images)).find_duplicates()
    assert strict["success"] is False
    assert strict["unreadable_images"] == [str(broken)]

    partial = Deduplicator(
        str(images),
        cfg=_cfg(fail_on_unreadable=False),
    ).find_duplicates()
    assert partial["success"] is True
    assert partial["status"] == "partial"
    assert partial["valid_images"] == 1
    assert partial["unreadable_images"] == [str(broken)]


def test_dataset_dedup_is_recursive_and_keeps_the_highest_resolution(tmp_path) -> None:
    images = tmp_path / "images"
    low = images / "nested" / "low.jpg"
    high = images / "high.jpg"
    _write_image(low, width=24, height=24)
    _write_image(high, width=64, height=64)

    result = Deduplicator(str(images)).find_duplicates(
        phash_threshold=0,
        cosine_threshold=0.99,
    )

    assert result["success"] is True
    assert result["total_images"] == 2
    assert result["total_duplicates"] == 1
    assert result["duplicate_groups"] == [[str(high.resolve()), str(low.resolve())]]
    assert result["suggested_remove"] == [str(low.resolve())]
    assert result["candidate_pairs"] == 1


def test_dataset_dedup_enforces_candidate_limit_and_supports_cancellation(tmp_path) -> None:
    images = tmp_path / "images"
    for index in range(3):
        _write_image(images / f"same_{index}.jpg")
    limited = Deduplicator(
        str(images),
        cfg=_cfg(max_candidate_pairs=1),
    ).find_duplicates(phash_threshold=0)
    assert limited["success"] is False
    assert "candidate count" in limited["error"].casefold()

    cancelled = Deduplicator(str(images)).find_duplicates(
        should_cancel=lambda: True
    )
    assert cancelled["success"] is False
    assert "cancelled" in cancelled["error"].casefold()


def test_dataset_dedup_forwards_cancellation_into_directory_scan(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from yolov8.data import deduplicator as dedup_module

    observed: list[object] = []

    def fake_iter(
        _directory,
        recursive=False,
        config=None,
        *,
        should_cancel=None,
    ):
        del recursive, config
        observed.append(should_cancel)
        if should_cancel is not None and should_cancel():
            raise RuntimeError("Duplicate scan was cancelled")
        return []

    def cancel() -> bool:
        return True

    monkeypatch.setattr(dedup_module, "iter_image_files", fake_iter)
    result = Deduplicator(str(tmp_path)).find_duplicates(should_cancel=cancel)

    assert observed == [cancel]
    assert result["success"] is False
    assert "cancelled" in result["error"].casefold()


@pytest.mark.parametrize("threshold", [1.5, True, float("nan"), float("inf")])
def test_dataset_dedup_rejects_non_integer_phash_thresholds(
    tmp_path,
    threshold,
) -> None:
    result = Deduplicator(str(tmp_path)).find_duplicates(
        phash_threshold=threshold,
    )

    assert result["success"] is False
    assert "must be an integer" in result["error"]


def test_dataset_dedup_cancels_between_quarantine_hashes(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from yolov8.data import deduplicator as dedup_module

    image_root = tmp_path / "images"
    image = image_root / "duplicate.jpg"
    label = image.with_suffix(".txt")
    _write_image(image)
    label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    original_hash = dedup_module.hash_file
    hash_calls = 0

    def counted_hash(path: Path) -> str:
        nonlocal hash_calls
        hash_calls += 1
        return original_hash(path)

    monkeypatch.setattr(dedup_module, "hash_file", counted_hash)
    result = Deduplicator(str(image_root)).quarantine_duplicates(
        [str(image)],
        should_cancel=lambda: hash_calls >= 1,
    )

    assert result["success"] is False
    assert "cancelled" in result["error"].casefold()
    assert hash_calls == 1
    assert image.is_file()
    assert label.is_file()
    assert not (tmp_path / ".images_dedup_quarantine").exists()


def test_dataset_dedup_quarantine_moves_image_and_label_with_manifest(tmp_path) -> None:
    dataset = tmp_path / "dataset"
    image_root = dataset / "images"
    duplicate = image_root / "train" / "nested" / "dup.jpg"
    label = dataset / "labels" / "train" / "nested" / "dup.txt"
    _write_image(duplicate)
    label.parent.mkdir(parents=True)
    label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    result = Deduplicator(str(image_root)).quarantine_duplicates([str(duplicate)])

    assert result["success"] is True
    assert result["quarantined_images"] == 1
    assert result["quarantined_labels"] == 1
    assert not duplicate.exists()
    assert not label.exists()
    quarantine = Path(result["quarantine_dir"])
    assert (quarantine / "images" / "train" / "nested" / "dup.jpg").is_file()
    assert (quarantine / "labels" / "train" / "nested" / "dup.txt").is_file()
    manifest = json.loads(Path(result["manifest_file"]).read_text(encoding="utf-8"))
    assert manifest["operation"] == "dataset_duplicate_quarantine"
    assert manifest["schema_version"] == 2
    assert manifest["artifacts"][0]["image_source"] == str(duplicate.resolve())

    restored = Deduplicator(str(image_root)).restore_quarantine(quarantine)
    assert restored["success"] is True
    assert restored["restored_images"] == 1
    assert restored["restored_labels"] == 1
    assert duplicate.is_file()
    assert label.is_file()
    assert not quarantine.exists()


def test_dataset_dedup_dry_run_and_invalid_selections_have_no_side_effects(tmp_path) -> None:
    image_root = tmp_path / "images"
    selected = image_root / "selected.jpg"
    outside = tmp_path / "outside.jpg"
    _write_image(selected)
    _write_image(outside)
    deduplicator = Deduplicator(str(image_root))

    dry_run = deduplicator.quarantine_duplicates([str(selected)], dry_run=True)
    assert dry_run["success"] is True
    assert dry_run["status"] == "dry_run"
    assert selected.is_file()
    assert not (tmp_path / ".images_dedup_quarantine").exists()

    escaped = deduplicator.quarantine_duplicates([str(outside)])
    assert escaped["success"] is False
    assert escaped["quarantined_images"] == 0
    assert outside.is_file()
    missing = deduplicator.quarantine_duplicates([str(image_root / "missing.jpg")])
    assert missing["success"] is False
    assert selected.is_file()


class _FailLabelMoveStore(DatasetDedupStore):
    @classmethod
    def _replace_with_retry(
        cls,
        source: Path,
        destination: Path,
        *,
        attempts: int,
        delay_seconds: float,
    ) -> None:
        if source.suffix == ".txt" and ".dedup_txn_" not in str(source):
            raise OSError("injected label move failure")
        super()._replace_with_retry(
            source,
            destination,
            attempts=attempts,
            delay_seconds=delay_seconds,
        )


class _FailLabelRestoreStore(DatasetDedupStore):
    @classmethod
    def _replace_with_retry(
        cls,
        source: Path,
        destination: Path,
        *,
        attempts: int,
        delay_seconds: float,
    ) -> None:
        if ".dedup_txn_" not in str(source) and source.suffix == ".txt":
            raise OSError("injected label restore failure")
        super()._replace_with_retry(
            source,
            destination,
            attempts=attempts,
            delay_seconds=delay_seconds,
        )


def test_dataset_dedup_rolls_back_image_when_label_move_fails(tmp_path) -> None:
    dataset = tmp_path / "dataset"
    image_root = dataset / "images"
    image = image_root / "train" / "dup.jpg"
    label = dataset / "labels" / "train" / "dup.txt"
    _write_image(image)
    label.parent.mkdir(parents=True)
    label.write_text("label", encoding="utf-8")

    result = Deduplicator(
        str(image_root),
        store=_FailLabelMoveStore(),
    ).quarantine_duplicates([str(image)])

    assert result["success"] is False
    assert "injected label move failure" in result["error"]
    assert image.is_file()
    assert label.is_file()
    assert not (dataset / ".images_dedup_quarantine").exists()


def test_dataset_dedup_rejects_multiple_labels_for_one_image(tmp_path) -> None:
    dataset = tmp_path / "dataset"
    image_root = dataset / "images"
    image = image_root / "train" / "dup.jpg"
    canonical_label = dataset / "labels" / "train" / "dup.txt"
    adjacent_label = image.with_suffix(".txt")
    _write_image(image)
    canonical_label.parent.mkdir(parents=True)
    canonical_label.write_text("canonical", encoding="utf-8")
    adjacent_label.write_text("adjacent", encoding="utf-8")

    result = Deduplicator(str(image_root)).quarantine_duplicates([str(image)])

    assert result["success"] is False
    assert "multiple labels" in result["error"].casefold()
    assert image.is_file()
    assert canonical_label.is_file()
    assert adjacent_label.is_file()


def test_dataset_dedup_restore_rejects_overwrite_and_rolls_back_failure(tmp_path) -> None:
    dataset = tmp_path / "dataset"
    image_root = dataset / "images"
    image = image_root / "train" / "dup.jpg"
    label = dataset / "labels" / "train" / "dup.txt"
    _write_image(image)
    label.parent.mkdir(parents=True)
    label.write_text("label", encoding="utf-8")
    quarantined = Deduplicator(str(image_root)).quarantine_duplicates([str(image)])
    quarantine = Path(quarantined["quarantine_dir"])

    _write_image(image, value=10)
    blocked = Deduplicator(str(image_root)).restore_quarantine(quarantine)
    assert blocked["success"] is False
    assert "already exists" in blocked["error"].casefold()
    assert image.is_file()
    assert (quarantine / "images" / "train" / "dup.jpg").is_file()

    image.unlink()
    failed = Deduplicator(
        str(image_root),
        store=_FailLabelRestoreStore(),
    ).restore_quarantine(quarantine)
    assert failed["success"] is False
    assert "injected label restore failure" in failed["error"]
    assert not image.exists()
    assert not label.exists()
    assert (quarantine / "images" / "train" / "dup.jpg").is_file()
    assert (quarantine / "labels" / "train" / "dup.txt").is_file()


def test_dataset_dedup_restore_rejects_manifest_target_escape(tmp_path) -> None:
    image_root = tmp_path / "images"
    image = image_root / "dup.jpg"
    outside = tmp_path / "outside.jpg"
    _write_image(image)
    result = Deduplicator(str(image_root)).quarantine_duplicates([str(image)])
    quarantine = Path(result["quarantine_dir"])
    manifest_path = Path(result["manifest_file"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"][0]["image_source"] = str(outside)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    restored = Deduplicator(str(image_root)).restore_quarantine(quarantine)

    assert restored["success"] is False
    assert "escapes" in restored["error"].casefold()
    assert not outside.exists()
    assert (quarantine / "images" / "dup.jpg").is_file()


def test_dataset_dedup_restores_labels_when_scanning_dataset_root(tmp_path) -> None:
    dataset = tmp_path / "dataset"
    image = dataset / "train" / "images" / "nested" / "dup.jpg"
    label = dataset / "train" / "labels" / "nested" / "dup.txt"
    _write_image(image)
    label.parent.mkdir(parents=True)
    label.write_text("label", encoding="utf-8")
    deduplicator = Deduplicator(str(dataset))

    quarantined = deduplicator.quarantine_duplicates([str(image)])
    assert quarantined["success"] is True
    restored = deduplicator.restore_quarantine(quarantined["quarantine_dir"])

    assert restored["success"] is True
    assert image.is_file()
    assert label.is_file()
