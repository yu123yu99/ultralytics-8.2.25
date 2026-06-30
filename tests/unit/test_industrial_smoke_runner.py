from pathlib import Path

import yaml

from yolov8.experiments.industrial_reports import ExperimentRecord, ReportBundle
from yolov8.experiments.industrial_service import IndustrialExperimentService
from yolov8.experiments.industrial_smoke import IndustrialSmokeRunner, SmokeRunSpec, SmokeSettings
from yolov8.utils.config import get_config


def test_smoke_runner_keeps_gpu_device_and_retries_cuda_oom_with_fallback_batch(tmp_path: Path):
    data_yaml = tmp_path / "dataset" / "data.yaml"
    data_yaml.parent.mkdir(parents=True)
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(data_yaml.parent).replace("\\", "/"),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": {0: "scratch"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    settings = SmokeSettings(
        data_config=data_yaml,
        run_specs=[SmokeRunSpec(name="oom_run", model_path="yolov8n.pt", epochs=3)],
        reports_dir=tmp_path / "runs" / "reports",
        train_project=tmp_path / "runs" / "train",
        predict_project=tmp_path / "runs" / "predict",
        device=0,
        imgsz=320,
        batch=8,
        fallback_batch=4,
        amp=True,
        optimizer="auto",
        summary_stem="summary",
        predict_conf=0.001,
        predict_iou=0.6,
    )
    train_calls = []

    def fake_train(overrides):
        train_calls.append((overrides["training.name"], overrides["training.batch_size"], overrides["training.device"]))
        if len(train_calls) == 1:
            raise RuntimeError("CUDA out of memory")
        run_dir = settings.train_project / overrides["training.name"]
        (run_dir / "weights").mkdir(parents=True)
        (run_dir / "weights" / "best.pt").write_text("weights", encoding="utf-8")
        (run_dir / "results.csv").write_text("epoch,metrics/mAP50(B)\n0,0.0\n", encoding="utf-8")
        return run_dir

    def fake_predict(run_name, model_path, data_config, device):
        assert device == "0"
        labels_dir = settings.predict_project / f"{run_name}_test" / "labels"
        labels_dir.mkdir(parents=True)
        return labels_dir

    def fake_eval(run_name, model_path, data_config, labels_dir):
        return ExperimentRecord(
            run_name=run_name,
            model_path=str(model_path),
            data_config=str(data_config),
            metrics={"mAP50": 0.0, "mAP50-95": 0.0, "Precision": 0.0, "Recall": 0.0},
            error_summary={"false_positive": 0, "false_negative": 0, "fps": 0.0, "inference_ms": 0.0},
            condition_summary={},
        )

    def fake_summary(run_names, stem):
        return ReportBundle(
            json_path=str(tmp_path / f"{stem}.json"),
            csv_path=str(tmp_path / f"{stem}.csv"),
            markdown_path=str(tmp_path / f"{stem}.md"),
        )

    runner = IndustrialSmokeRunner(
        settings,
        train_runner=fake_train,
        predict_runner=fake_predict,
        eval_runner=fake_eval,
        summarize_runner=fake_summary,
        cuda_checker=lambda device: True,
    )

    result = runner.run()

    assert train_calls == [("oom_run", 8, "0"), ("oom_run", 4, "0")]
    assert result.runs[0].batch_used == 4
    assert Path(result.runs[0].best_weights).parts[-2:] == ("weights", "best.pt")
    assert result.summary.markdown_path.endswith("summary.md")


def test_smoke_settings_uses_configured_reports_dir(tmp_path: Path):
    data_yaml = tmp_path / "dataset" / "data.yaml"
    data_yaml.parent.mkdir(parents=True)
    data_yaml.write_text("path: .\nnames: {0: scratch}\n", encoding="utf-8")
    reports_dir = tmp_path / "reports" / "mvtec_smoke"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
experiments:
  industrial_defect:
    dataset_root: {(tmp_path / "datasets").as_posix()}
    reports_dir: {(tmp_path / "reports" / "default").as_posix()}
    default_classes: [scratch]
    condition_tags: [real_mvtec, mask_to_bbox, controlled_lighting]
    manifest_filename: manifest.yaml
    evaluation_split: test
    iou_threshold: 0.5
    random_seed: 42
    smoke:
      data_config: {data_yaml.as_posix()}
      reports_dir: {reports_dir.as_posix()}
      train_project: {(tmp_path / "runs" / "train").as_posix()}
      predict_project: {(tmp_path / "runs" / "predict").as_posix()}
      summary_stem: summary
      device: 0
      imgsz: 320
      batch: 8
      fallback_batch: 4
      amp: true
      optimizer: auto
      predict_conf: 0.001
      predict_iou: 0.6
      runs:
      - name: smoke
        model_path: yolov8n.pt
        epochs: 3
""".strip(),
        encoding="utf-8",
    )

    settings = IndustrialExperimentService(get_config(str(config_path)))._smoke_settings(
        data_config=None,
        stem=None,
        device=None,
    )

    assert settings.reports_dir == reports_dir
