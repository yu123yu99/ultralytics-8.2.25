from yolov8.utils.inference_config import (
    DEFAULT_MODEL_PATH,
    build_inference_params,
    get_inference_model_path,
    get_inference_output_dir,
)


class _Config:
    def __init__(self, values):
        self.values = values

    def get(self, key, default=None):
        return self.values.get(key, default)


def test_inference_helpers_read_legacy_keys_through_migration_layer():
    cfg = {
        "model": {
            "type": "legacy.pt",
        },
        "inference": {
            "conf_threshold": 0.62,
            "iou_threshold": 0.41,
            "img_size": 736,
            "half_precision": True,
            "device": "cpu",
            "output_dir": "legacy-runs",
        },
    }

    params = build_inference_params(cfg)

    assert get_inference_model_path(cfg) == "legacy.pt"
    assert get_inference_output_dir(cfg) == "legacy-runs"
    assert params == {
        "conf": 0.62,
        "iou": 0.41,
        "device": "cpu",
        "imgsz": 736,
        "half": True,
    }


def test_inference_helpers_prefer_canonical_prediction_keys():
    cfg = {
        "prediction": {
            "conf": 0.28,
            "iou": 0.52,
            "device": "cuda:0",
            "imgsz": 960,
            "half_precision": False,
            "model_path": "canonical.pt",
            "output_dir": "runs/canonical",
        }
    }

    params = build_inference_params(cfg)

    assert get_inference_model_path(cfg) == "canonical.pt"
    assert get_inference_output_dir(cfg) == "runs/canonical"
    assert params == {
        "conf": 0.28,
        "iou": 0.52,
        "device": "cuda:0",
        "imgsz": 960,
        "half": False,
    }


def test_inference_helpers_read_legacy_keys_from_config_objects():
    cfg = _Config(
        {
            "inference.conf_threshold": 0.61,
            "inference.iou_threshold": 0.39,
            "inference.device": "cpu",
            "inference.img_size": 704,
            "inference.half_precision": True,
        }
    )

    assert build_inference_params(cfg) == {
        "conf": 0.61,
        "iou": 0.39,
        "device": "cpu",
        "imgsz": 704,
        "half": True,
    }


def test_inference_helpers_expose_single_default_model_path():
    assert get_inference_model_path({}) == DEFAULT_MODEL_PATH


def test_inference_paths_resolve_against_config_directory(tmp_path):
    config_file = tmp_path / "runtime" / "config.yaml"
    model_file = config_file.parent / "models" / "detector.pt"
    model_file.parent.mkdir(parents=True)
    config_file.write_text("prediction: {}\n", encoding="utf-8")
    model_file.write_bytes(b"model")
    cfg = _Config(
        {
            "prediction.model_path": "models/detector.pt",
            "prediction.output_dir": "runs/predict",
        }
    )
    cfg._config_file = config_file

    assert get_inference_model_path(cfg) == str(model_file.resolve())
    assert get_inference_output_dir(cfg) == str(
        (config_file.parent / "runs" / "predict").resolve()
    )


def test_installed_inference_resolves_packaged_default_model(tmp_path, monkeypatch):
    from yolov8.utils.common import runtime_paths

    package_root = tmp_path / "site-packages" / "yolov8"
    model_path = package_root / "weights" / "yolov8n.pt"
    model_path.parent.mkdir(parents=True)
    (package_root / "__init__.py").write_text("", encoding="utf-8")
    model_path.write_bytes(b"model")
    monkeypatch.setattr(runtime_paths, "PACKAGE_ROOT", package_root)
    monkeypatch.setenv(runtime_paths.RUNTIME_HOME_ENV, str(tmp_path / "runtime"))

    assert get_inference_model_path({}) == str(model_path.resolve())
