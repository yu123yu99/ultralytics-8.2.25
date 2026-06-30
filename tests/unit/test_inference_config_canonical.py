from yolov8.utils.inference_config import (
    DEFAULT_MODEL_PATH,
    build_inference_params,
    get_inference_model_path,
    get_inference_output_dir,
)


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


def test_inference_helpers_expose_single_default_model_path():
    assert get_inference_model_path({}) == DEFAULT_MODEL_PATH
