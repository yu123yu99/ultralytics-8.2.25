import json
from pathlib import Path

from yolov8.commands.experiment import ExperimentCommand
from yolov8.experiments.industrial_service import IndustrialExperimentService, _configured_eval_kwargs


def test_experiment_init_creates_yolo_dataset_skeleton(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    dataset_root = tmp_path / "datasets"
    reports_root = tmp_path / "reports"
    config_path.write_text(
        f"""
experiments:
  industrial_defect:
    dataset_root: {dataset_root.as_posix()}
    reports_dir: {reports_root.as_posix()}
    default_classes: [scratch, crack]
    condition_tags: [normal, glare]
    manifest_filename: manifest.yaml
    evaluation_split: test
    iou_threshold: 0.5
    random_seed: 42
""".strip(),
        encoding="utf-8",
    )

    exit_code = ExperimentCommand().run(["--config", str(config_path), "init", "--name", "industrial_defect_v1"])

    dataset_dir = dataset_root / "industrial_defect_v1"
    assert exit_code == 0
    assert (dataset_dir / "images/train").is_dir()
    assert (dataset_dir / "labels/test").is_dir()
    assert (dataset_dir / "data.yaml").is_file()
    assert (dataset_dir / "manifest.yaml").is_file()


def test_experiment_validate_empty_dataset_reports_without_crashing(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    dataset_root = tmp_path / "datasets"
    reports_root = tmp_path / "reports"
    config_path.write_text(
        f"""
experiments:
  industrial_defect:
    dataset_root: {dataset_root.as_posix()}
    reports_dir: {reports_root.as_posix()}
    default_classes: [scratch, crack]
    condition_tags: [normal]
    manifest_filename: manifest.yaml
    evaluation_split: test
    iou_threshold: 0.5
    random_seed: 42
""".strip(),
        encoding="utf-8",
    )
    command = ExperimentCommand()
    assert command.run(["--config", str(config_path), "init", "--name", "industrial_defect_v1"]) == 0

    data_yaml = dataset_root / "industrial_defect_v1" / "data.yaml"
    exit_code = ExperimentCommand().run(["--config", str(config_path), "validate", "--data", str(data_yaml)])

    assert exit_code == 0


def test_experiment_summarize_combines_existing_run_records(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    reports_root = tmp_path / "reports"
    run_dir = reports_root / "runs" / "baseline_yolov8n"
    run_dir.mkdir(parents=True)
    (run_dir / "result.json").write_text(
        json.dumps(
            {
                "run_name": "baseline_yolov8n",
                "model_path": "model.pt",
                "data_config": "data.yaml",
                "metrics": {"mAP50": 0.8, "mAP50-95": 0.5, "Precision": 0.7, "Recall": 0.6},
                "error_summary": {"false_positive": 1, "false_negative": 2, "fps": 50.0, "inference_ms": 20.0},
                "condition_summary": {},
            }
        ),
        encoding="utf-8",
    )
    config_path.write_text(
        f"""
experiments:
  industrial_defect:
    dataset_root: {(tmp_path / "datasets").as_posix()}
    reports_dir: {reports_root.as_posix()}
    default_classes: [scratch, crack]
    condition_tags: [normal]
    manifest_filename: manifest.yaml
    evaluation_split: test
    iou_threshold: 0.5
    random_seed: 42
""".strip(),
        encoding="utf-8",
    )

    exit_code = ExperimentCommand().run(
        ["--config", str(config_path), "summarize", "--runs", "baseline_yolov8n"]
    )

    assert exit_code == 0
    assert (reports_root / "industrial_summary.json").is_file()


def test_experiment_import_mvtec_cli_invokes_service(tmp_path: Path, monkeypatch):
    config_path = tmp_path / "config.yaml"
    source_root = tmp_path / "source"
    source_root.mkdir()
    config_path.write_text(
        f"""
experiments:
  industrial_defect:
    dataset_root: {(tmp_path / "datasets").as_posix()}
    reports_dir: {(tmp_path / "reports").as_posix()}
    default_classes: [scratch]
    condition_tags: [real_mvtec, mask_to_bbox, controlled_lighting]
    manifest_filename: manifest.yaml
    evaluation_split: test
    iou_threshold: 0.5
    random_seed: 42
    mvtec:
      repo_id: local/mvtec
      source_cache_dir: {(tmp_path / "cache").as_posix()}
      split_counts:
        train: 1
        val: 1
        test: 1
      classes: [scratch]
      condition_tags: [real_mvtec, mask_to_bbox, controlled_lighting]
""".strip(),
        encoding="utf-8",
    )
    called = {}

    def fake_import(self, **kwargs):
        called.update(kwargs)
        return {"dataset_dir": "dataset", "total_images": 3}

    monkeypatch.setattr(IndustrialExperimentService, "import_mvtec_dataset", fake_import, raising=False)

    exit_code = ExperimentCommand().run(
        [
            "--config",
            str(config_path),
            "import-mvtec",
            "--name",
            "mvtec_unit",
            "--source-root",
            str(source_root),
            "--train-per-class",
            "1",
            "--val-per-class",
            "1",
            "--test-per-class",
            "1",
        ]
    )

    assert exit_code == 0
    assert called["dataset_name"] == "mvtec_unit"
    assert called["source_root"] == str(source_root)
    assert called["split_counts"] == {"train": 1, "val": 1, "test": 1}


def test_experiment_smoke_cli_invokes_service(tmp_path: Path, monkeypatch):
    data_yaml = tmp_path / "dataset" / "data.yaml"
    data_yaml.parent.mkdir()
    data_yaml.write_text("path: .\nnames: {0: scratch}\n", encoding="utf-8")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
experiments:
  industrial_defect:
    dataset_root: {(tmp_path / "datasets").as_posix()}
    reports_dir: {(tmp_path / "reports").as_posix()}
    default_classes: [scratch]
    condition_tags: [real_mvtec, mask_to_bbox, controlled_lighting]
    manifest_filename: manifest.yaml
    evaluation_split: test
    iou_threshold: 0.5
    random_seed: 42
    smoke:
      data_config: {data_yaml.as_posix()}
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
    called = {}

    def fake_smoke(self, **kwargs):
        called.update(kwargs)
        return {"summary": {"markdown_path": "summary.md"}}

    monkeypatch.setattr(IndustrialExperimentService, "run_smoke_comparison", fake_smoke, raising=False)

    exit_code = ExperimentCommand().run(["--config", str(config_path), "smoke", "--data", str(data_yaml)])

    assert exit_code == 0
    assert called["data_config"] == str(data_yaml)


def test_industrial_eval_kwargs_resolves_auto_validation_device(monkeypatch):
    class _Config:
        def get(self, key, default=None):
            return {
                "validation.device": "auto",
                "validation.imgsz": 320,
                "validation.batch": 8,
            }.get(key, default)

    monkeypatch.setattr(
        "yolov8.experiments.industrial_service.resolve_validation_device",
        lambda value: "0" if value == "auto" else value,
    )

    kwargs = _configured_eval_kwargs(_Config())

    assert kwargs["device"] == "0"
    assert kwargs["imgsz"] == 320
    assert kwargs["batch"] == 8
