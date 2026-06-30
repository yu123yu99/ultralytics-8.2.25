from pathlib import Path

import yaml

from yolov8.experiments.industrial_manifest import (
    IndustrialManifest,
    ManifestBatch,
    create_manifest_template,
    load_manifest,
)


def test_manifest_template_round_trip_records_source_metadata(tmp_path: Path):
    manifest_path = tmp_path / "manifest.yaml"
    create_manifest_template(
        manifest_path,
        dataset_name="industrial_defect_v1",
        classes=["scratch", "crack"],
        condition_tags=["normal", "glare"],
    )

    manifest = load_manifest(manifest_path)

    assert manifest.dataset_name == "industrial_defect_v1"
    assert manifest.classes == ["scratch", "crack"]
    assert manifest.condition_tags == ["normal", "glare"]
    assert manifest.batches[0].batch_id == "batch_001"
    assert manifest.batches[0].camera_model == ""


def test_manifest_validation_reports_missing_required_batch_fields(tmp_path: Path):
    manifest_path = tmp_path / "manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "dataset_name": "industrial_defect_v1",
                "classes": ["scratch"],
                "condition_tags": ["normal"],
                "batches": [{"batch_id": "", "conditions": ["unknown"]}],
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    manifest = load_manifest(manifest_path)
    issues = manifest.validate()

    assert any("batch_id" in issue for issue in issues)
    assert any("unknown" in issue for issue in issues)


def test_manifest_dataclass_can_be_serialized(tmp_path: Path):
    manifest = IndustrialManifest(
        dataset_name="industrial_defect_v1",
        classes=["scratch"],
        condition_tags=["normal"],
        batches=[
            ManifestBatch(
                batch_id="batch_001",
                capture_date="2026-06-08",
                camera_model="camera-a",
                resolution="1920x1080",
                light_type="ring",
                light_angle="45",
                sample_type="metal",
                defect_classes=["scratch"],
                conditions=["normal"],
                image_dir="images/train",
                label_dir="labels/train",
            )
        ],
    )
    target = tmp_path / "manifest.yaml"

    manifest.save(target)
    loaded = load_manifest(target)

    assert loaded.batches[0].camera_model == "camera-a"
