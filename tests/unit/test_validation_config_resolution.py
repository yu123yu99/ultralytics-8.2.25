from yolov8.core.val import build_validation_params
from yolov8.utils.device_resolution import resolve_validation_device


class _Config:
    def __init__(self, values):
        self._values = values

    def get(self, key, default=None):
        return self._values.get(key, default)


def test_build_validation_params_prefers_validation_config():
    cfg = _Config(
        {
            "validation.imgsz": 704,
            "training.imgsz": 512,
            "validation.batch": 6,
            "training.batch_size": 12,
            "validation.device": "cpu",
            "training.device": "cuda:0",
            "validation.conf": 0.002,
            "prediction.conf": 0.25,
            "validation.iou": 0.55,
            "prediction.iou": 0.7,
            "validation.plots": False,
            "validation.save_json": False,
        }
    )

    params = build_validation_params(cfg, "data.yaml")

    assert params == {
        "data": "data.yaml",
        "imgsz": 704,
        "batch": 6,
        "device": "cpu",
        "conf": 0.002,
        "iou": 0.55,
        "plots": False,
        "save_json": False,
    }


def test_build_validation_params_falls_back_to_training_and_prediction_config():
    cfg = _Config(
        {
            "training.imgsz": 512,
            "training.batch_size": 12,
            "prediction.device": "cuda:0",
            "prediction.conf": 0.33,
            "prediction.iou": 0.44,
            "validation.plots": True,
            "validation.save_json": True,
        }
    )

    params = build_validation_params(cfg, "data.yaml")

    assert params["imgsz"] == 512
    assert params["batch"] == 12
    assert params["device"] == "cuda:0"
    assert params["conf"] == 0.33
    assert params["iou"] == 0.44
    assert params["plots"] is True
    assert params["save_json"] is True


def test_build_validation_params_explicit_kwargs_override_config():
    cfg = _Config(
        {
            "validation.imgsz": 704,
            "validation.batch": 6,
            "validation.device": "cpu",
            "validation.conf": 0.002,
            "validation.iou": 0.55,
            "validation.plots": False,
            "validation.save_json": False,
        }
    )

    params = build_validation_params(
        cfg,
        "data.yaml",
        imgsz=320,
        batch=2,
        device="cuda:1",
        conf=0.5,
        iou=0.45,
        plots=True,
        save_json=True,
    )

    assert params["imgsz"] == 320
    assert params["batch"] == 2
    assert params["device"] == "cuda:1"
    assert params["conf"] == 0.5
    assert params["iou"] == 0.45
    assert params["plots"] is True
    assert params["save_json"] is True


def test_build_validation_params_ignores_none_overrides():
    cfg = _Config(
        {
            "validation.imgsz": 704,
            "validation.batch": 6,
            "validation.device": "cpu",
            "validation.conf": 0.002,
            "validation.iou": 0.55,
            "validation.plots": False,
            "validation.save_json": False,
        }
    )

    params = build_validation_params(
        cfg,
        "data.yaml",
        imgsz=None,
        batch=None,
        device=None,
        conf=None,
        iou=None,
        plots=None,
        save_json=None,
    )

    assert params["imgsz"] == 704
    assert params["batch"] == 6
    assert params["device"] == "cpu"
    assert params["conf"] == 0.002
    assert params["iou"] == 0.55
    assert params["plots"] is False
    assert params["save_json"] is False


def test_build_validation_params_forwards_output_and_worker_controls():
    cfg = _Config(
        {
            "validation.imgsz": 320,
            "validation.batch": 2,
            "validation.device": "cpu",
            "validation.conf": 0.001,
            "validation.iou": 0.6,
            "validation.plots": False,
            "validation.save_json": False,
            "validation.workers": 1,
            "validation.project": "runs/custom-val",
            "validation.name": "acceptance",
            "validation.exist_ok": True,
        }
    )

    params = build_validation_params(cfg, "data.yaml")

    assert params["workers"] == 1
    assert params["project"] == "runs/custom-val"
    assert params["name"] == "acceptance"
    assert params["exist_ok"] is True


def test_resolve_validation_device_auto_prefers_cuda_zero_when_available():
    assert resolve_validation_device("auto", cuda_available=lambda: True) == "0"


def test_resolve_validation_device_auto_falls_back_to_cpu_without_cuda():
    assert resolve_validation_device("auto", cuda_available=lambda: False) == "cpu"


def test_resolve_validation_device_preserves_explicit_devices():
    assert resolve_validation_device(0, cuda_available=lambda: False) == "0"
    assert resolve_validation_device("0", cuda_available=lambda: False) == "0"
    assert resolve_validation_device("cuda:0", cuda_available=lambda: False) == "cuda:0"
    assert resolve_validation_device("cpu", cuda_available=lambda: True) == "cpu"
    assert resolve_validation_device("0,1", cuda_available=lambda: False) == "0,1"


def test_build_validation_params_resolves_auto_device_from_config():
    cfg = _Config(
        {
            "validation.device": "auto",
            "validation.imgsz": 320,
            "validation.batch": 8,
        }
    )

    params = build_validation_params(cfg, "data.yaml", cuda_available=lambda: True)

    assert params["device"] == "0"
