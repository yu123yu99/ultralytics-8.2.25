from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml


CONFIG_PATHS = (
    Path("config.yaml"),
    Path("config.example.yaml"),
    Path("config.yaml.stable"),
    Path("yolov8/config.yaml"),
    Path("yolov8/config/default_config.yaml"),
)


class RecordingLogger:
    def __init__(self) -> None:
        self.errors: list[str] = []

    @staticmethod
    def _message(message: object, args: tuple[object, ...]) -> str:
        return str(message) % args if args else str(message)

    def error(self, message: object, *args: object, **_kwargs: object) -> None:
        self.errors.append(self._message(message, args))

    def info(self, _message: object, *_args: object, **_kwargs: object) -> None:
        return None

    def warning(self, _message: object, *_args: object, **_kwargs: object) -> None:
        return None


def _write_coco(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_voc(path: Path, *, malformed: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if malformed:
        path.write_text("<annotation>", encoding="utf-8")
        return
    path.write_text(
        "<annotation><size><width>100</width><height>100</height></size>"
        "<object><name>person</name><bndbox><xmin>10</xmin><ymin>20</ymin>"
        "<xmax>30</xmax><ymax>60</ymax></bndbox></object></annotation>",
        encoding="utf-8",
    )


def test_legacy_conversion_configuration_is_synchronized() -> None:
    configs = [
        yaml.safe_load(path.read_text(encoding="utf-8"))["data_convert"]
        for path in CONFIG_PATHS
    ]

    assert all(config == configs[0] for config in configs)
    assert configs[0]["overwrite"] is False
    assert configs[0]["coco"]["create_data_yaml"] is False
    assert configs[0]["voc"]["default_classes"][14] == "person"


@pytest.mark.parametrize("value", [0, 1.5, True, float("nan")])
def test_legacy_conversion_rejects_invalid_transaction_retry_attempts(
    value: object,
) -> None:
    from yolov8.data.legacy_conversion_config import LegacyConversionSettings

    with pytest.raises(ValueError):
        LegacyConversionSettings.from_config(
            {"data_convert": {"transaction_retry_attempts": value}}
        )


@pytest.mark.parametrize("value", [-0.1, True, float("inf"), float("nan")])
def test_legacy_conversion_rejects_invalid_transaction_retry_delay(
    value: object,
) -> None:
    from yolov8.data.legacy_conversion_config import LegacyConversionSettings

    with pytest.raises(ValueError):
        LegacyConversionSettings.from_config(
            {"data_convert": {"transaction_retry_delay_seconds": value}}
        )


def test_conversion_store_retries_transient_access_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yolov8.data import conversion_artifact_store as module
    from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings

    output = tmp_path / "converted"
    attempts = 0
    real_replace = module.os.replace

    def transient_replace(source: object, destination: object) -> None:
        nonlocal attempts
        if Path(source).name == "sample.txt":
            attempts += 1
            if attempts == 1:
                raise PermissionError("simulated transient access conflict")
        real_replace(source, destination)

    monkeypatch.setattr(module.os, "replace", transient_replace)
    store = module.ConversionArtifactStore(FilesystemRetrySettings(2, 0))

    committed = store.commit(
        output,
        {Path("sample.txt"): "0 0.5 0.5 1 1\n"},
        overwrite=False,
    )

    assert attempts == 2
    assert committed == [output / "sample.txt"]
    assert committed[0].is_file()


def test_conversion_atomic_write_retries_transient_access_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yolov8.data import conversion_artifact_store as module
    from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings

    target = tmp_path / "classes.txt"
    attempts = 0
    real_replace = module.os.replace

    def transient_replace(source: object, destination: object) -> None:
        nonlocal attempts
        if Path(destination) == target.resolve():
            attempts += 1
            if attempts == 1:
                raise PermissionError("simulated transient access conflict")
        real_replace(source, destination)

    monkeypatch.setattr(module.os, "replace", transient_replace)

    result = module.atomic_write_text(
        target,
        "person\n",
        filesystem_retry_settings=FilesystemRetrySettings(2, 0),
    )

    assert attempts == 2
    assert result == target.resolve()
    assert target.read_text(encoding="utf-8") == "person\n"
    assert not list(tmp_path.glob(".*.tmp"))


def test_coco_converter_aligns_class_order_clips_boxes_and_reports_collisions(
    tmp_path: Path,
) -> None:
    from yolov8.data.coco_converter import COCOToYOLOConverter

    source = tmp_path / "instances.json"
    _write_coco(
        source,
        {
            "categories": [
                {"id": 20, "name": "second"},
                {"id": 10, "name": "first"},
            ],
            "images": [
                {"id": 1, "file_name": "same.jpg", "width": 100, "height": 100},
                {"id": 2, "file_name": "../same.jpg", "width": 100, "height": 100},
            ],
            "annotations": [
                {"image_id": 1, "category_id": 20, "bbox": [-10, 0, 20, 10]}
            ],
        },
    )
    converter = COCOToYOLOConverter(str(source))

    result = converter.convert_all(str(tmp_path / "out"))

    assert converter.get_classes() == ["second", "first"]
    assert converter.cat_id_to_idx == {20: 0, 10: 1}
    assert converter.convert_bbox([-10, 0, 20, 10], 100, 100) == pytest.approx(
        (0.05, 0.05, 0.1, 0.1)
    )
    assert result["success"] is True
    assert result["status"] == "partial"
    assert result["failed_count"] == 1
    assert (tmp_path / "out" / "labels" / "same.txt").read_text(
        encoding="utf-8"
    ) == "0 0.050000 0.050000 0.100000 0.100000"
    assert (tmp_path / "out" / "classes.txt").read_text(
        encoding="utf-8"
    ) == "second\nfirst\n"


def test_coco_batch_conflict_preserves_existing_output(tmp_path: Path) -> None:
    from yolov8.data.coco_converter import COCOToYOLOConverter

    source = tmp_path / "instances.json"
    _write_coco(
        source,
        {
            "categories": [{"id": 1, "name": "person"}],
            "images": [
                {"id": 1, "file_name": "frame.jpg", "width": 100, "height": 100}
            ],
            "annotations": [
                {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]}
            ],
        },
    )
    output = tmp_path / "out"
    existing = output / "labels" / "frame.txt"
    existing.parent.mkdir(parents=True)
    existing.write_text("original\n", encoding="utf-8")

    result = COCOToYOLOConverter(str(source)).convert_all(str(output))

    assert result["success"] is False
    assert result["status"] == "failed"
    assert "overwrite is disabled" in result["error"]
    assert existing.read_text(encoding="utf-8") == "original\n"
    assert not (output / "classes.txt").exists()
    assert not (output / "conversion_report.json").exists()


def test_coco_data_yaml_requires_real_splits(tmp_path: Path) -> None:
    from yolov8.data.coco_converter import COCOToYOLOConverter

    source = tmp_path / "instances.json"
    _write_coco(
        source,
        {
            "categories": [{"id": 1, "name": "person"}],
            "images": [],
            "annotations": [],
        },
    )
    converter = COCOToYOLOConverter(str(source))
    dataset = tmp_path / "dataset"
    (dataset / "images" / "train").mkdir(parents=True)
    (dataset / "images" / "val").mkdir(parents=True)
    destination = tmp_path / "data.yaml"

    converter.create_data_yaml(str(destination), str(dataset))

    parsed = yaml.safe_load(destination.read_text(encoding="utf-8"))
    assert parsed["path"] == str(dataset.resolve())
    assert parsed["train"] == "images/train"
    assert parsed["val"] == "images/val"
    assert "test" not in parsed
    assert parsed["names"] == {0: "person"}

    unsplit = tmp_path / "unsplit"
    (unsplit / "images").mkdir(parents=True)
    with pytest.raises(ValueError, match="infer dataset splits"):
        converter.create_data_yaml(str(tmp_path / "invalid.yaml"), str(unsplit))
    assert not (tmp_path / "invalid.yaml").exists()


def test_voc_cli_writes_classes_report_and_real_exit_codes(tmp_path: Path) -> None:
    from yolov8.data.voc_converter import main

    source = tmp_path / "voc"
    _write_voc(source / "sample.xml")
    class_file = tmp_path / "input_classes.txt"
    class_file.write_text("person\n", encoding="utf-8")
    output = tmp_path / "labels"

    assert main(
        [
            "--input",
            str(source),
            "--output",
            str(output),
            "--classes",
            str(class_file),
        ]
    ) == 0
    assert (output / "sample.txt").exists()
    assert (tmp_path / "classes.txt").read_text(encoding="utf-8") == "person\n"
    report = json.loads(
        (tmp_path / "conversion_report.json").read_text(encoding="utf-8")
    )
    assert report["status"] == "ok"
    assert report["converted_files"] == 1

    malformed_source = tmp_path / "malformed"
    _write_voc(malformed_source / "bad.xml", malformed=True)
    assert main(
        [
            "--input",
            str(malformed_source),
            "--output",
            str(tmp_path / "bad_labels"),
            "--classes",
            str(class_file),
        ]
    ) == 1
    assert not (tmp_path / "bad_labels").exists()


def test_coco_cli_does_not_emit_unusable_data_yaml_by_default(
    tmp_path: Path,
) -> None:
    from yolov8.data.coco_converter import main

    source = tmp_path / "instances.json"
    _write_coco(
        source,
        {
            "categories": [{"id": 1, "name": "person"}],
            "images": [
                {"id": 1, "file_name": "frame.jpg", "width": 100, "height": 100}
            ],
            "annotations": [
                {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]}
            ],
        },
    )
    output = tmp_path / "converted"

    assert main(["--input", str(source), "--output", str(output)]) == 0
    assert (output / "labels" / "frame.txt").exists()
    assert (output / "classes.txt").exists()
    assert (output / "conversion_report.json").exists()
    assert not (tmp_path / "data.yaml").exists()


def test_workflow_runner_rejects_failed_voc_conversion(tmp_path: Path) -> None:
    from yolov8.core.workflow_data_conversion import WorkflowDataConversionRunner

    source = tmp_path / "voc"
    _write_voc(source / "bad.xml", malformed=True)
    config = {
        "data_convert": {
            "voc": {
                "enabled": True,
                "input_dir": str(source),
                "output_dir": str(tmp_path / "labels"),
                "classes_file": "",
                "default_classes": ["person"],
            },
            "coco": {"enabled": False},
        }
    }
    recorder = RecordingLogger()

    assert WorkflowDataConversionRunner(config, recorder).run() is False
    assert recorder.errors
    assert not (tmp_path / "labels").exists()


def test_object_level_conversion_errors_produce_partial_reports(
    tmp_path: Path,
) -> None:
    from yolov8.data.coco_converter import COCOToYOLOConverter
    from yolov8.data.voc_converter import VOCToYOLOConverter

    coco_source = tmp_path / "bad_box.json"
    _write_coco(
        coco_source,
        {
            "categories": [{"id": 1, "name": "person"}],
            "images": [
                {"id": 1, "file_name": "frame.jpg", "width": 100, "height": 100}
            ],
            "annotations": [
                {"image_id": 1, "category_id": 1, "bbox": [200, 200, 10, 10]}
            ],
        },
    )
    coco_result = COCOToYOLOConverter(str(coco_source)).convert_all(
        str(tmp_path / "coco_out")
    )

    voc_source = tmp_path / "voc_unknown"
    _write_voc(voc_source / "sample.xml")
    voc_result = VOCToYOLOConverter(["vehicle"]).convert_dir(
        str(voc_source), str(tmp_path / "voc_out")
    )

    assert coco_result["success"] is True
    assert coco_result["status"] == "partial"
    assert coco_result["annotations_skipped"] == 1
    assert coco_result["failed_count"] == 1
    assert voc_result["success"] is True
    assert voc_result["status"] == "partial"
    assert voc_result["annotations_skipped"] == 1
    assert voc_result["failed_count"] == 1
