from pathlib import Path

import yaml

from yolov8.experiments.industrial_error_analysis import analyze_detection_errors


def _write_label(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_error_analysis_counts_true_false_and_missed_detections_by_condition(tmp_path: Path):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(tmp_path),
                "test": "images/test",
                "names": {0: "scratch", 1: "crack"},
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    _write_label(tmp_path / "labels/test/a.txt", ["0 0.500000 0.500000 0.200000 0.200000"])
    _write_label(tmp_path / "labels/test/b.txt", ["1 0.500000 0.500000 0.200000 0.200000"])
    _write_label(tmp_path / "predictions/a.txt", ["0 0.900000 0.500000 0.500000 0.200000 0.200000"])
    _write_label(tmp_path / "predictions/b.txt", ["0 0.800000 0.500000 0.500000 0.200000 0.200000"])
    manifest_path = tmp_path / "manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "dataset_name": "industrial_defect_v1",
                "classes": ["scratch", "crack"],
                "condition_tags": ["normal", "glare"],
                "samples": [
                    {"image": "images/test/a.jpg", "conditions": ["normal"]},
                    {"image": "images/test/b.jpg", "conditions": ["glare"]},
                ],
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    result = analyze_detection_errors(
        data_config=data_yaml,
        prediction_labels_dir=tmp_path / "predictions",
        manifest_path=manifest_path,
        split="test",
        iou_threshold=0.5,
        default_condition="normal",
    )

    assert result.summary.true_positive == 1
    assert result.summary.false_positive == 1
    assert result.summary.false_negative == 1
    assert result.summary.misclassification == 1
    assert result.by_condition["normal"].true_positive == 1
    assert result.by_condition["glare"].false_positive == 1
    assert result.by_condition["glare"].false_negative == 1
