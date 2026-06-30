from pathlib import Path

import pytest
import yaml
from PIL import Image

from yolov8.experiments.industrial_manifest import load_manifest
from yolov8.experiments.industrial_mvtec_importer import MvtecImporter, MvtecImportSettings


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
    )

    with pytest.raises(ValueError, match="outside source_root"):
        MvtecImporter(settings).run()
