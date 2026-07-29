from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import torch

from yolov8.deployment.packaging_utils import DeploymentPackager
from yolov8.models.tasks import parse_model
from yolov8.models.yolov8.base import BaseModel
from yolov8.vision.camera_calibration import CameraCalibrator


def test_deployment_loader_snippets_preserve_each_backend():
    packager = DeploymentPackager(
        config_manager=SimpleNamespace(get=lambda *_args: None),
        logger=SimpleNamespace(),
    )

    assert "onnxruntime" in packager._get_model_load_code(".onnx")
    assert "tensorrt" in packager._get_model_load_code(".engine")
    assert "openvino" in packager._get_model_load_code(
        "dir",
        "model_openvino_model",
    )
    assert "openvino" not in packager._get_model_load_code("dir", "model")
    assert "import torch" in packager._get_model_load_code(".pt")


def test_base_model_apply_returns_same_instance():
    model = BaseModel()
    model.model = torch.nn.ModuleList([torch.nn.Identity()])

    assert model._apply(lambda tensor: tensor) is model


def test_parse_model_preserves_source_config_and_stores_instance_metadata():
    config = {
        "nc": 1,
        "backbone": [[-1, 1, "Conv", [8, 3, 1]]],
        "head": [],
    }
    original = deepcopy(config)

    model, _ = parse_model(config, ch=3, verbose=False)
    second_model, _ = parse_model(config, ch=3, verbose=False)

    assert config == original
    assert "np" in model[0].__dict__
    assert "np" in second_model[0].__dict__


def test_camera_calibration_loads_optional_q_and_closes_archive(tmp_path):
    required = {
        "camera_matrix_left": np.eye(3),
        "camera_matrix_right": np.eye(3),
        "dist_coeffs_left": np.zeros(5),
        "dist_coeffs_right": np.zeros(5),
        "R": np.eye(3),
        "T": np.zeros(3),
        "E": np.eye(3),
        "F": np.eye(3),
    }
    without_q = tmp_path / "without_q.npz"
    with_q = tmp_path / "with_q.npz"
    np.savez(without_q, **required)
    np.savez(with_q, **required, Q=np.eye(4))

    assert CameraCalibrator.load_calibration(str(without_q))["Q"] is None
    assert np.array_equal(CameraCalibrator.load_calibration(str(with_q))["Q"], np.eye(4))
    without_q.unlink()
    with_q.unlink()
