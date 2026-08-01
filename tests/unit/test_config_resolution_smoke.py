import shutil
import uuid
from pathlib import Path

import yaml


WORKSPACE_TMP_ROOT = Path(__file__).resolve().parents[2] / "tests" / ".tmp_config_resolution"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _make_project_dir() -> Path:
    project_dir = WORKSPACE_TMP_ROOT / uuid.uuid4().hex
    project_dir.mkdir(parents=True, exist_ok=True)
    return project_dir


def test_config_manager_merges_package_defaults_with_root_overrides(monkeypatch):
    project_dir = _make_project_dir()
    monkeypatch.delenv("YOLOV8_CONFIG_DIR", raising=False)
    monkeypatch.delenv("YOLOV8_CONFIG_PATH", raising=False)
    monkeypatch.chdir(project_dir)

    try:
        _write_yaml(
            project_dir / "yolov8" / "config.yaml",
            {
                "prediction": {"conf": 0.25, "iou": 0.7},
                "vlm_rule_engine": {"enabled": True},
            },
        )
        _write_yaml(
            project_dir / "config.yaml",
            {
                "model": {"type": "custom.pt"},
                "prediction": {"conf": 0.41},
            },
        )

        from yolov8.utils.common.env_config import ConfigManager

        cfg = ConfigManager("config.yaml")

        assert Path(cfg.config_path) == (project_dir / "config.yaml").resolve()
        assert cfg.get("model.type") == "custom.pt"
        assert cfg.get("prediction.conf") == 0.41
        assert cfg.get("prediction.iou") == 0.7
        assert cfg.get("vlm_rule_engine.enabled") is True
    finally:
        shutil.rmtree(project_dir, ignore_errors=True)


def test_config_manager_save_persists_only_user_overrides(monkeypatch):
    project_dir = _make_project_dir()
    monkeypatch.delenv("YOLOV8_CONFIG_DIR", raising=False)
    monkeypatch.delenv("YOLOV8_CONFIG_PATH", raising=False)
    monkeypatch.chdir(project_dir)

    try:
        _write_yaml(
            project_dir / "yolov8" / "config.yaml",
            {
                "prediction": {"conf": 0.25, "iou": 0.7},
                "video": {"frame_skip": 3},
            },
        )
        _write_yaml(project_dir / "config.yaml", {"model": {"type": "custom.pt"}})

        from yolov8.utils.common.env_config import ConfigManager

        cfg = ConfigManager("config.yaml")
        cfg.set("prediction.conf", 0.61)
        assert cfg.save() is True

        saved = yaml.safe_load((project_dir / "config.yaml").read_text(encoding="utf-8"))
        assert saved["prediction"]["conf"] == 0.61
        assert saved["prediction"]["model_path"] == "custom.pt"
        assert "model" not in saved
        assert "iou" not in saved.get("prediction", {})
        assert "video" not in saved
    finally:
        shutil.rmtree(project_dir, ignore_errors=True)


def test_config_manager_applies_environment_overrides_without_persisting_them(
    monkeypatch,
):
    project_dir = _make_project_dir()
    monkeypatch.delenv("YOLOV8_CONFIG_DIR", raising=False)
    monkeypatch.delenv("YOLOV8_CONFIG_PATH", raising=False)
    monkeypatch.setenv("YOLO_TRAINING_EPOCHS", "123")
    monkeypatch.chdir(project_dir)

    try:
        _write_yaml(
            project_dir / "yolov8" / "config.yaml",
            {"training": {"epochs": 10}},
        )
        _write_yaml(
            project_dir / "config.yaml",
            {"training": {"epochs": 20}},
        )

        from yolov8.utils.common.env_config import ConfigManager

        cfg = ConfigManager("config.yaml")

        assert cfg.get("training.epochs") == 123
        assert cfg.save() is True
        saved = yaml.safe_load(
            (project_dir / "config.yaml").read_text(encoding="utf-8")
        )
        assert saved["training"]["epochs"] == 20
    finally:
        shutil.rmtree(project_dir, ignore_errors=True)


def test_get_config_respects_env_config_dir(monkeypatch):
    config_dir = _make_project_dir() / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    _write_yaml(config_dir / "config.yaml", {"model": {"type": "env.pt"}})
    monkeypatch.delenv("YOLOV8_CONFIG_PATH", raising=False)
    monkeypatch.setenv("YOLOV8_CONFIG_DIR", str(config_dir.resolve()))

    try:
        from yolov8.utils.config import get_config

        cfg = get_config()

        assert Path(cfg.config_path) == (config_dir / "config.yaml").resolve()
        assert cfg.get("model.type") == "env.pt"
    finally:
        shutil.rmtree(config_dir.parent, ignore_errors=True)


def test_config_manager_mirrors_canonical_prediction_keys_to_legacy_getters(monkeypatch):
    project_dir = _make_project_dir()
    monkeypatch.delenv("YOLOV8_CONFIG_DIR", raising=False)
    monkeypatch.delenv("YOLOV8_CONFIG_PATH", raising=False)
    monkeypatch.chdir(project_dir)

    try:
        _write_yaml(project_dir / "yolov8" / "config.yaml", {"version": "1.0.0"})
        _write_yaml(
            project_dir / "config.yaml",
            {
                "prediction": {
                    "model_path": "weights/canonical.pt",
                    "device": "cpu",
                    "imgsz": 768,
                    "half_precision": True,
                    "conf": 0.42,
                    "iou": 0.37,
                    "max_det": 777,
                    "output_dir": "runs/predict",
                },
                "training": {
                    "device": "cuda:0",
                    "imgsz": 896,
                    "model_path": "weights/train.pt",
                },
                "system": {"device": "mps"},
                "paths": {"output": "runs/root"},
            },
        )

        from yolov8.utils.common.env_config import ConfigManager

        cfg = ConfigManager("config.yaml")

        assert cfg.get("model.type") == "weights/canonical.pt"
        assert cfg.get("model.path") == "weights/canonical.pt"
        assert cfg.get("model.weights_path") == "weights/canonical.pt"
        assert cfg.get("model.device") == "cpu"
        assert cfg.get("model.imgsz") == 768
        assert cfg.get("model.half") is True
        assert cfg.get("detection.confidence_threshold") == 0.42
        assert cfg.get("detection.iou_threshold") == 0.37
        assert cfg.get("detection.max_detections") == 777
        assert cfg.get("inference.output_dir") == "runs/predict"
        assert cfg.get("training.device") == "cuda:0"
        assert cfg.get("training.imgsz") == 896
        assert cfg.get("training.model_path") == "weights/train.pt"
        assert cfg.get("system.device") == "mps"
        assert cfg.get("paths.output") == "runs/root"
    finally:
        shutil.rmtree(project_dir, ignore_errors=True)


def test_config_manager_uses_packaged_defaults_from_clean_working_directory(
    monkeypatch,
):
    working_dir = _make_project_dir()
    runtime_home = _make_project_dir()
    monkeypatch.delenv("YOLOV8_CONFIG_DIR", raising=False)
    monkeypatch.delenv("YOLOV8_CONFIG_PATH", raising=False)
    monkeypatch.delenv("YOLOV8_PROJECT_ROOT", raising=False)
    monkeypatch.setenv("YOLOV8_HOME", str(runtime_home))
    monkeypatch.chdir(working_dir)

    try:
        from yolov8.utils.common.env_config import ConfigManager

        cfg = ConfigManager("config.yaml")

        assert cfg._defaults_file == (PROJECT_ROOT / "yolov8" / "config.yaml").resolve()
        assert Path(cfg.config_path) == (runtime_home / "config.yaml").resolve()
        assert cfg.get("prediction.model_path") == "yolov8/weights/yolov8n.pt"
    finally:
        shutil.rmtree(working_dir, ignore_errors=True)
        shutil.rmtree(runtime_home, ignore_errors=True)
