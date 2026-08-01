from pathlib import Path

import pytest
import yaml
from PIL import Image

from yolov8.experiments import industrial_mvtec_importer as importer_module
from yolov8.experiments.industrial_manifest import load_manifest
from yolov8.experiments.industrial_mvtec_importer import (
    MvtecImporter,
    MvtecImportSettings,
    _format_yolo_bbox,
)


def _save_rgb(path: Path, size: tuple[int, int] = (10, 10)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (30, 30, 30)).save(path)


def _save_mask(path: Path, size: tuple[int, int] = (10, 10)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("L", size, 0)
    for x in range(2, 6):
        for y in range(3, 8):
            image.putpixel((x, y), 255)
    image.save(path)


def test_mvtec_importer_converts_local_masks_to_yolo_dataset(tmp_path: Path):
    source_root = tmp_path / "source"
    samples = []
    for index in range(3):
        image_rel = f"data/data_1/{index:03d}-16.png"
        mask_rel = f"fields/defect_mask/defect_mask_1/{index:03d}_mask-11.png"
        _save_rgb(source_root / image_rel)
        _save_mask(source_root / mask_rel)
        samples.append(
            {
                "filepath": image_rel,
                "category": {"label": "capsule"},
                "defect": {"label": "scratch"},
                "split": "test",
                "defect_mask": {"mask_path": mask_rel},
            }
        )
    (source_root / "samples.json").write_text(yaml.safe_dump({"samples": samples}), encoding="utf-8")

    output_dir = tmp_path / "datasets" / "mvtec_unit"
    settings = MvtecImportSettings(
        dataset_name="mvtec_unit",
        output_dir=output_dir,
        source_root=source_root,
        repo_id="local/mvtec",
        classes=["scratch"],
        condition_tags=["real_mvtec", "mask_to_bbox", "controlled_lighting"],
        split_counts={"train": 1, "val": 1, "test": 1},
        random_seed=7,
        download_workers=1,
    )

    result = MvtecImporter(settings).run()

    assert result.total_images == 3
    assert result.split_counts == {"train": 1, "val": 1, "test": 1}
    assert (output_dir / "images/train").is_dir()
    label_text = (output_dir / "labels/train/scratch_capsule_000_16.txt").read_text(encoding="utf-8").strip()
    parts = label_text.split()
    assert parts[0] == "0"
    assert len(parts) == 5
    assert all(0 <= float(value) <= 1 for value in parts[1:])

    data_yaml = yaml.safe_load((output_dir / "data.yaml").read_text(encoding="utf-8"))
    assert "path" not in data_yaml
    assert data_yaml["nc"] == 1
    assert data_yaml["names"] == {0: "scratch"}
    manifest = load_manifest(output_dir / "manifest.yaml")
    assert manifest.dataset_name == "mvtec_unit"
    assert len(manifest.samples) == 3
    assert "real_mvtec" in manifest.samples[0].conditions


def test_mvtec_importer_rejects_source_paths_outside_source_root(tmp_path: Path):
    source_root = tmp_path / "source"
    outside_root = tmp_path / "outside"
    image_rel = "../outside/escaped.png"
    mask_rel = "../outside/escaped_mask.png"
    _save_rgb(outside_root / "escaped.png")
    _save_mask(outside_root / "escaped_mask.png")
    source_root.mkdir()
    (source_root / "samples.json").write_text(
        yaml.safe_dump(
            {
                "samples": [
                    {
                        "filepath": image_rel,
                        "category": {"label": "capsule"},
                        "defect": {"label": "scratch"},
                        "split": "test",
                        "defect_mask": {"mask_path": mask_rel},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    settings = MvtecImportSettings(
        dataset_name="mvtec_escape",
        output_dir=tmp_path / "datasets" / "mvtec_escape",
        source_root=source_root,
        repo_id="local/mvtec",
        classes=["scratch"],
        condition_tags=["real_mvtec"],
        split_counts={"train": 1, "val": 0, "test": 0},
        random_seed=7,
        download_workers=1,
    )

    with pytest.raises(ValueError, match="outside source_root"):
        MvtecImporter(settings).run()


@pytest.mark.parametrize(
    "bbox",
    [
        (0.4423828125, 0.4521484375, 0.115234375, 0.904296875),
        (0.4794921875, 0.5029296875, 0.123046875, 0.994140625),
        (0.495, 0.8572222222, 0.44, 0.2855555556),
    ],
)
def test_mvtec_bbox_serialization_keeps_rounded_edges_in_bounds(bbox):
    parts = _format_yolo_bbox(0, bbox).split()
    center_x, center_y, width, height = map(float, parts[1:])

    assert center_x - width / 2 >= 0
    assert center_x + width / 2 <= 1
    assert center_y - height / 2 >= 0
    assert center_y + height / 2 <= 1


def test_mvtec_selection_is_seeded_and_stratified_by_source_metadata(
    tmp_path: Path,
):
    samples = [
        {
            "filepath": f"images/{category}_{index}.png",
            "category": {"label": category},
            "defect": {"label": "scratch"},
            "split": "test",
            "defect_mask": {"mask_path": f"masks/{category}_{index}.png"},
        }
        for category in ("capsule", "metal_nut")
        for index in range(3)
    ]

    def selected(seed: int):
        settings = MvtecImportSettings(
            dataset_name="mvtec_stratified",
            output_dir=tmp_path / f"output_{seed}",
            source_root=tmp_path,
            repo_id="local/mvtec",
            classes=["scratch"],
            condition_tags=["real_mvtec"],
            split_counts={"train": 2, "val": 2, "test": 2},
            random_seed=seed,
            download_workers=1,
        )
        return MvtecImporter(settings)._select_samples(samples)

    first = selected(7)
    repeated = selected(7)
    different_seed = selected(11)

    assert [
        item.source["filepath"] for item in first
    ] == [
        item.source["filepath"] for item in repeated
    ]
    assert [
        item.source["filepath"] for item in first
    ] != [
        item.source["filepath"] for item in different_seed
    ]
    for split in ("train", "val", "test"):
        categories = {
            item.source["category"]["label"]
            for item in first
            if item.target_split == split
        }
        assert categories == {"capsule", "metal_nut"}


def _rerun_fixture(root: Path) -> tuple[Path, list[dict]]:
    source_root = root / "source"
    samples = []
    for category in ("capsule", "metal_nut"):
        for index in range(3):
            image_rel = f"images/{category}-sample-{index}.png"
            mask_rel = f"masks/{category}-mask-{index}.png"
            _save_rgb(source_root / image_rel)
            _save_mask(source_root / mask_rel)
            samples.append(
                {
                    "filepath": image_rel,
                    "category": {"label": category},
                    "defect": {"label": "scratch"},
                    "split": "test",
                    "defect_mask": {"mask_path": mask_rel},
                }
            )
    (source_root / "samples.json").write_text(
        yaml.safe_dump({"samples": samples}),
        encoding="utf-8",
    )
    return source_root, samples


def _rerun_settings(source_root: Path, output_dir: Path, seed: int):
    return MvtecImportSettings(
        dataset_name="mvtec_rerun",
        output_dir=output_dir,
        source_root=source_root,
        repo_id="local/mvtec",
        classes=["scratch"],
        condition_tags=["real_mvtec"],
        split_counts={"train": 2, "val": 2, "test": 2},
        random_seed=seed,
        download_workers=1,
    )


def test_mvtec_rerun_atomically_replaces_prior_split_contents(tmp_path) -> None:
    source_root, _samples = _rerun_fixture(tmp_path)
    output_dir = tmp_path / "datasets" / "mvtec_rerun"

    MvtecImporter(_rerun_settings(source_root, output_dir, 7)).run()
    first_manifest = load_manifest(output_dir / "manifest.yaml")
    first_paths = {sample.image for sample in first_manifest.samples}

    MvtecImporter(_rerun_settings(source_root, output_dir, 11)).run()
    second_manifest = load_manifest(output_dir / "manifest.yaml")
    second_paths = {sample.image for sample in second_manifest.samples}
    actual_paths = {
        path.relative_to(output_dir).as_posix()
        for path in (output_dir / "images").rglob("*")
        if path.is_file()
    }

    assert first_paths != second_paths
    assert actual_paths == second_paths
    assert len(actual_paths) == 6
    assert not (first_paths - second_paths).intersection(actual_paths)
    assert len(list((output_dir / "labels").rglob("*.txt"))) == 6
    assert not list(output_dir.parent.glob(".mvtec_rerun.staging_*"))
    assert not list(output_dir.parent.glob(".mvtec_rerun.backup_*"))


def test_mvtec_failed_rebuild_preserves_previous_dataset(
    tmp_path,
    monkeypatch,
) -> None:
    source_root, _samples = _rerun_fixture(tmp_path)
    output_dir = tmp_path / "datasets" / "mvtec_rerun"
    MvtecImporter(_rerun_settings(source_root, output_dir, 7)).run()
    before = {
        path.relative_to(output_dir).as_posix(): path.read_bytes()
        for path in output_dir.rglob("*")
        if path.is_file()
    }
    monkeypatch.setattr(
        importer_module,
        "_bbox_from_mask",
        lambda *_args: (_ for _ in ()).throw(
            RuntimeError("simulated conversion failure")
        ),
    )

    with pytest.raises(RuntimeError, match="simulated conversion failure"):
        MvtecImporter(_rerun_settings(source_root, output_dir, 11)).run()

    after = {
        path.relative_to(output_dir).as_posix(): path.read_bytes()
        for path in output_dir.rglob("*")
        if path.is_file()
    }
    assert after == before
    assert not list(output_dir.parent.glob(".mvtec_rerun.staging_*"))
