import json
from pathlib import Path

from yolov8.experiments.industrial_reports import ExperimentRecord, export_experiment_summary


def test_export_experiment_summary_writes_json_csv_and_markdown(tmp_path: Path):
    records = [
        ExperimentRecord(
            run_name="baseline_yolov8n",
            model_path="runs/train/baseline/weights/best.pt",
            data_config="datasets/industrial_defect_v1/data.yaml",
            metrics={"mAP50": 0.8, "mAP50-95": 0.5, "Precision": 0.7, "Recall": 0.6},
            error_summary={"false_positive": 2, "false_negative": 3, "fps": 55.5, "inference_ms": 18.0},
            condition_summary={"glare": {"false_positive": 1, "false_negative": 2}},
        )
    ]

    bundle = export_experiment_summary(records, tmp_path, "industrial_summary")

    payload = json.loads(Path(bundle.json_path).read_text(encoding="utf-8"))
    csv_text = Path(bundle.csv_path).read_text(encoding="utf-8")
    md_text = Path(bundle.markdown_path).read_text(encoding="utf-8")
    assert payload["records"][0]["run_name"] == "baseline_yolov8n"
    assert "mAP50" in csv_text
    assert "false_positive" in csv_text
    assert "glare" in md_text
