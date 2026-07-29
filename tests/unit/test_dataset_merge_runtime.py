from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from yolov8.data.dataset_merge_config import DatasetMergeSettings
from yolov8.data.dataset_merger import DatasetMerger, main
from yolov8.data.dataset_split_config import DatasetSplitSettings
from yolov8.data.dataset_split_store import DatasetSplitStore
from yolov8.utils.common.hashing import hash_file


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATHS = (
    PROJECT_ROOT / "config.yaml",
    PROJECT_ROOT / "config.example.yaml",
    PROJECT_ROOT / "config.yaml.stable",
    PROJECT_ROOT / "yolov8" / "config.yaml",
    PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
)


def _write_pair(
    root: Path,
    *,
    split: str,
    relative: str,
    layout: str = "split_first",
    payload: bytes = b"image",
) -> None:
    relative_path = Path(relative)
    if layout == "split_first":
        image_root = root / split / "images"
        label_root = root / split / "labels"
    else:
        image_root = root / "images" / split
        label_root = root / "labels" / split
    image = image_root / relative_path
    label = label_root / relative_path.with_suffix(".txt")
    image.parent.mkdir(parents=True, exist_ok=True)
    label.parent.mkdir(parents=True, exist_ok=True)
    image.write_bytes(payload)
    label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")


def _write_classes(root: Path, names: list[str]) -> None:
    (root / "data.yaml").write_text(
        yaml.safe_dump({"names": names}, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def _valid_sources(tmp_path: Path) -> tuple[Path, Path]:
    source_a = tmp_path / "source_a"
    source_b = tmp_path / "source_b"
    _write_pair(source_a, split="train", relative="nested/a.jpg", payload=b"a")
    _write_pair(source_a, split="val", relative="a_val.png", payload=b"a-val")
    _write_pair(
        source_b,
        split="train",
        relative="nested/b.jpg",
        layout="type_first",
        payload=b"b",
    )
    _write_pair(
        source_b,
        split="val",
        relative="b_val.png",
        layout="type_first",
        payload=b"b-val",
    )
    _write_classes(source_a, ["cat", "dog"])
    _write_classes(source_b, ["cat", "dog"])
    return source_a, source_b


def test_dataset_merge_config_blocks_are_synchronized_and_names_are_safe() -> None:
    blocks = [yaml.safe_load(path.read_text(encoding="utf-8"))["data_merge"] for path in CONFIG_PATHS]
    assert all(block == blocks[0] for block in blocks[1:])
    for invalid in ("..", "CON", "bad:name.json", "trailing."):
        with pytest.raises(ValueError, match="safe filename"):
            DatasetMergeSettings.from_config(
                {"data_merge": {"manifest_filename": invalid}}
            )
    with pytest.raises(ValueError, match="safe filename"):
        DatasetSplitSettings.from_config(
            {"data_split": {"manifest_filename": ".."}}
        )


def test_dataset_merge_writes_verified_namespaced_output_and_reuses_it(tmp_path) -> None:
    source_a, source_b = _valid_sources(tmp_path)
    output = tmp_path / "merged"

    first = DatasetMerger(source_a, source_b, output).merge()

    assert first["success"] is True
    assert first["status"] == "ok"
    assert first["split_counts"] == {"train": 2, "val": 2, "test": 0}
    expected = {
        "train/images/a/nested/a.jpg",
        "train/labels/a/nested/a.txt",
        "train/images/b/nested/b.jpg",
        "train/labels/b/nested/b.txt",
        "val/images/a/a_val.png",
        "val/labels/a/a_val.txt",
        "val/images/b/b_val.png",
        "val/labels/b/b_val.txt",
    }
    assert expected.issubset(
        {
            path.relative_to(output).as_posix()
            for path in output.rglob("*")
            if path.is_file()
        }
    )
    data_yaml = yaml.safe_load((output / "data.yaml").read_text(encoding="utf-8"))
    assert data_yaml == {
        "path": ".",
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": ["cat", "dog"],
    }
    manifest = json.loads((output / "merge_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["artifacts"]) == 4
    for record in manifest["artifacts"]:
        assert hash_file(output / record["image_output"]) == record["image_sha256"]
        assert hash_file(output / record["label_output"]) == record["label_sha256"]
    assert manifest["managed_files"][0]["path"] == "data.yaml"
    assert hash_file(output / "data.yaml") == manifest["managed_files"][0]["sha256"]

    second = DatasetMerger(source_a, source_b, output).merge()
    assert second["success"] is True
    assert second["status"] == "unchanged"


def test_dataset_merge_rejects_incomplete_ambiguous_and_mismatched_sources(tmp_path) -> None:
    source_a, source_b = _valid_sources(tmp_path)
    output = tmp_path / "merged"
    (source_b / "labels" / "train" / "nested" / "b.txt").unlink()
    missing = DatasetMerger(source_a, source_b, output).merge()
    assert missing["success"] is False
    assert "unmatched" in missing["error"].casefold()
    assert not output.exists()

    _write_pair(
        source_b,
        split="train",
        relative="nested/b.jpg",
        layout="type_first",
        payload=b"b",
    )
    duplicate = source_a / "train" / "images" / "nested" / "a.png"
    duplicate.write_bytes(b"duplicate-stem")
    ambiguous = DatasetMerger(source_a, source_b, output).merge()
    assert ambiguous["success"] is False
    assert "duplicate" in ambiguous["error"].casefold()
    assert not output.exists()

    duplicate.unlink()
    _write_classes(source_b, ["dog", "cat"])
    mismatched = DatasetMerger(source_a, source_b, output).merge()
    assert mismatched["success"] is False
    assert "class mappings" in mismatched["error"].casefold()
    assert not output.exists()


def test_dataset_merge_detects_tampering_and_overwrite_removes_stale_files(tmp_path) -> None:
    source_a, source_b = _valid_sources(tmp_path)
    output = tmp_path / "merged"
    assert DatasetMerger(source_a, source_b, output).merge()["success"] is True
    merged_image = output / "train" / "images" / "a" / "nested" / "a.jpg"
    merged_image.write_bytes(b"tampered")
    (output / "stale.bin").write_bytes(b"stale")

    blocked = DatasetMerger(source_a, source_b, output).merge()
    assert blocked["success"] is False
    assert merged_image.read_bytes() == b"tampered"

    repaired = DatasetMerger(source_a, source_b, output, overwrite=True).merge()
    assert repaired["success"] is True
    assert merged_image.read_bytes() == b"a"
    assert not (output / "stale.bin").exists()


class _FailInstallStore(DatasetSplitStore):
    @classmethod
    def _replace_with_retry(
        cls,
        source: Path,
        destination: Path,
        *,
        attempts: int,
        delay_seconds: float,
    ) -> None:
        if ".split_" in source.name and destination.name == "merged":
            raise OSError("injected install failure")
        super()._replace_with_retry(
            source,
            destination,
            attempts=attempts,
            delay_seconds=delay_seconds,
        )


def test_dataset_merge_rolls_back_existing_output_and_cancellation_is_clean(tmp_path) -> None:
    source_a, source_b = _valid_sources(tmp_path)
    output = tmp_path / "merged"
    output.mkdir()
    marker = output / "original.txt"
    marker.write_text("preserve", encoding="utf-8")

    failed = DatasetMerger(
        source_a,
        source_b,
        output,
        overwrite=True,
        store=_FailInstallStore(),
    ).merge()
    assert failed["success"] is False
    assert "injected install failure" in failed["error"]
    assert marker.read_text(encoding="utf-8") == "preserve"
    assert list(output.iterdir()) == [marker]

    cancelled_output = tmp_path / "cancelled"
    cancelled = DatasetMerger(source_a, source_b, cancelled_output).merge(
        should_cancel=lambda: True
    )
    assert cancelled["success"] is False
    assert "cancelled" in cancelled["error"].casefold()
    assert not cancelled_output.exists()


def test_dataset_merge_rejects_overlapping_roots_and_exposes_cli_status(tmp_path) -> None:
    source_a, source_b = _valid_sources(tmp_path)
    overlap = DatasetMerger(source_a, source_b, source_a / "output").merge()
    assert overlap["success"] is False
    assert "contain" in overlap["error"].casefold()

    output = tmp_path / "cli_output"
    assert main(
        [
            "--dataset-a",
            str(source_a),
            "--dataset-b",
            str(source_b),
            "--output",
            str(output),
        ]
    ) == 0
    assert main(
        [
            "--dataset-a",
            str(tmp_path / "missing"),
            "--dataset-b",
            str(source_b),
            "--output",
            str(tmp_path / "failed_cli"),
        ]
    ) == 1
