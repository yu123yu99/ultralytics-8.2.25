from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml

from yolov8.utils.ai import model_explainer as explainer_module
from yolov8.utils.ai.model_explainer import (
    ExplanationResult,
    ModelExplainer,
    create_model_explainer,
)
from yolov8.utils.ai.model_explainer_config import ModelExplainerSettings
from yolov8.utils.ai import model_explainer_config as config_module
from yolov8.utils.ai import model_explainer_runtime as runtime


CONFIG_FILES = (
    Path("config.yaml"),
    Path("config.example.yaml"),
    Path("config.yaml.stable"),
    Path("yolov8/config.yaml"),
    Path("yolov8/config/default_config.yaml"),
)


def _config(tmp_path: Path, **overrides):
    values = {
        "output_dir": str(tmp_path / "outputs"),
        "image_size": 16,
        "device": "cpu",
        "confidence": 0.25,
        "iou": 0.45,
        "gradcam_alpha": 0.4,
        "attention_alpha": 0.4,
        "attention_blur_kernel": 3,
        "attention_sigma_scale": 0.35,
        "medium_confidence_threshold": 0.5,
        "low_uncertainty_threshold": 0.8,
        "fallback_to_detection_heatmap": True,
    }
    values.update(overrides)
    return {"model_explainer": values}


class _TinyNetwork(nn.Module):
    def __init__(self, *, transpose_output: bool = False):
        super().__init__()
        self.conv = nn.Conv2d(3, 6, kernel_size=3, padding=1, bias=False)
        nn.init.constant_(self.conv.weight, 0.1)
        self.transpose_output = transpose_output

    def forward(self, tensor):
        output = self.conv(tensor).mean(dim=(-1, -2)).unsqueeze(-1)
        return output.transpose(1, 2) if self.transpose_output else output


class _Boxes:
    def __init__(self, xyxy=None, conf=None, cls=None):
        self.xyxy = np.asarray(
            [[1.0, 1.0, 8.0, 8.0]] if xyxy is None else xyxy,
            dtype=np.float32,
        )
        self.conf = np.asarray([0.8] if conf is None else conf, dtype=np.float32)
        self.cls = np.asarray([1.0] if cls is None else cls, dtype=np.float32)


class _FakeYolo:
    def __init__(
        self,
        *,
        boxes=None,
        network=None,
        prediction_error=None,
        results=None,
        close_error=None,
    ):
        self.model = network if network is not None else _TinyNetwork()
        self._results = [SimpleNamespace(boxes=boxes if boxes is not None else _Boxes())] if results is None else results
        self.prediction_error = prediction_error
        self.close_error = close_error
        self.predict_calls = []
        self.closed = False

    def predict(self, image, **kwargs):
        self.predict_calls.append((image, kwargs))
        if self.prediction_error is not None:
            raise self.prediction_error
        return self._results

    def close(self):
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


def _write_image(path: Path, *, shape=(12, 18, 3)) -> np.ndarray:
    image = np.zeros(shape, dtype=np.uint8)
    image[2:10, 3:14] = (30, 160, 240)
    assert cv2.imwrite(str(path), image)
    return image


def test_configuration_is_synchronized_and_defaults_load():
    sections = []
    for path in CONFIG_FILES:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        sections.append(data["model_explainer"])
    assert all(section == sections[0] for section in sections[1:])
    settings = ModelExplainerSettings.from_config()
    assert settings.output_dir == Path("runs/explanations")
    assert settings.device in {"cpu", "cuda:0"}
    assert settings.attention_blur_kernel == 21


class _KeywordGetter:
    def __init__(self, values):
        self.values = values

    def get(self, key, *, default):
        return self.values.get(key, default)


def test_configuration_supports_flat_mapping_and_keyword_getter(tmp_path):
    nested = _config(tmp_path)["model_explainer"]
    flat = {f"model_explainer.{key}": value for key, value in nested.items()}
    assert ModelExplainerSettings.from_config(flat).image_size == 16
    assert ModelExplainerSettings.from_config(_KeywordGetter(flat)).output_dir == tmp_path / "outputs"


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("output_dir", "", "non-empty path"),
        ("image_size", True, "finite number"),
        ("image_size", 0, "greater than zero"),
        ("image_size", 1.5, "positive integer"),
        ("image_size", float("inf"), "finite number"),
        ("device", True, "device string"),
        ("device", "", "must not be empty"),
        ("confidence", True, "finite number"),
        ("confidence", "bad", "finite number"),
        ("confidence", float("nan"), "finite number"),
        ("confidence", 1.1, "between 0 and 1"),
        ("attention_sigma_scale", -1, "greater than zero"),
        ("attention_blur_kernel", True, "positive odd integer"),
        ("attention_blur_kernel", "bad", "positive odd integer"),
        ("attention_blur_kernel", float("inf"), "positive odd integer"),
        ("attention_blur_kernel", -1, "positive odd integer"),
        ("attention_blur_kernel", 2, "positive odd integer"),
        ("fallback_to_detection_heatmap", 1, "boolean"),
    ],
)
def test_configuration_rejects_invalid_values(tmp_path, key, value, message):
    with pytest.raises(ValueError, match=message):
        ModelExplainerSettings.from_config(_config(tmp_path, **{key: value}))


def test_configuration_rejects_missing_source_and_inverted_thresholds(tmp_path):
    with pytest.raises(ValueError, match="Missing model explainer config"):
        ModelExplainerSettings.from_config({})
    with pytest.raises(TypeError, match="provide get"):
        ModelExplainerSettings.from_config(object())
    with pytest.raises(ValueError, match="must not exceed"):
        ModelExplainerSettings.from_config(
            _config(
                tmp_path,
                medium_confidence_threshold=0.9,
                low_uncertainty_threshold=0.8,
            )
        )


def test_config_source_uses_global_manager(monkeypatch):
    sentinel = object()
    monkeypatch.setattr("yolov8.utils.config.get_config_manager", lambda: sentinel)
    assert config_module._source(None) is sentinel
    assert config_module._source({}) == {}


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((2, 3), dtype=np.uint8),
        np.zeros((2, 3, 1), dtype=np.uint16),
        np.zeros((2, 3, 3), dtype=np.float32),
        np.zeros((2, 3, 4), dtype=np.uint8),
    ],
)
def test_validate_image_array_accepts_supported_shapes(image):
    result = runtime.validate_image_array(image)
    assert result.flags.c_contiguous


@pytest.mark.parametrize(
    ("image", "error", "message"),
    [
        ("image", TypeError, "numpy"),
        (np.zeros((0, 3, 3), dtype=np.uint8), ValueError, "empty"),
        (np.zeros((2, 3, 2), dtype=np.uint8), ValueError, "shape"),
        (np.zeros((2, 3, 3), dtype=bool), TypeError, "numeric"),
        (np.full((2, 3, 3), np.nan), ValueError, "finite"),
    ],
)
def test_validate_image_array_rejects_invalid_images(image, error, message):
    with pytest.raises(error, match=message):
        runtime.validate_image_array(image)


def test_load_image_and_scalar_validators(tmp_path):
    source = tmp_path / "source.png"
    image = _write_image(source)
    path, loaded = runtime.load_image(source)
    assert path == source
    assert loaded.shape == image.shape
    assert runtime.validate_target_class(None) is None
    assert runtime.validate_target_class(np.int64(2)) == 2
    assert runtime.validate_blur_kernel(np.int64(0)) == 0
    assert runtime.validate_blur_kernel(5) == 5


@pytest.mark.parametrize(
    ("value", "error", "message"),
    [
        ("", ValueError, "non-empty"),
        ("missing.png", FileNotFoundError, "does not exist"),
    ],
)
def test_load_image_rejects_invalid_paths(value, error, message):
    with pytest.raises(error, match=message):
        runtime.load_image(value)


def test_load_image_rejects_undecodable_file(tmp_path):
    source = tmp_path / "broken.png"
    source.write_text("not an image", encoding="utf-8")
    with pytest.raises(ValueError, match="decode"):
        runtime.load_image(source)


@pytest.mark.parametrize(
    ("value", "error"),
    [(True, TypeError), ("1", TypeError), (-1, ValueError)],
)
def test_target_class_rejects_invalid_values(value, error):
    with pytest.raises(error, match="target_class"):
        runtime.validate_target_class(value)


@pytest.mark.parametrize(
    ("value", "error"),
    [(True, TypeError), (1.5, TypeError), (-1, ValueError), (2, ValueError)],
)
def test_blur_kernel_rejects_invalid_values(value, error):
    with pytest.raises(error, match="blur_kernel"):
        runtime.validate_blur_kernel(value)


def test_detection_analysis_uses_native_types_and_image_normalized_importance():
    image = np.zeros((10, 20, 3), dtype=np.uint8)
    detections = [
        {"confidence": 0.9, "bbox": [-5, 1, 10, 9]},
        {"confidence": 0.3},
    ]
    normalized = runtime.normalize_detections(detections, image.shape)
    summary = runtime.prediction_summary(normalized)
    uncertainty = runtime.uncertainty_analysis(
        normalized,
        medium_threshold=0.5,
        low_threshold=0.8,
    )
    importance = runtime.feature_importance(normalized, image.shape)
    assert summary == {
        "average_confidence": pytest.approx(0.6),
        "min_confidence": pytest.approx(0.3),
        "max_confidence": pytest.approx(0.9),
        "total_detections": 2,
    }
    assert uncertainty["uncertainty_level"] == "medium"
    assert isinstance(uncertainty["confidence_std"], float)
    assert importance == {"detection_0": pytest.approx(0.36)}


def test_empty_and_low_high_uncertainty_contracts():
    assert runtime.prediction_summary(())["total_detections"] == 0
    assert runtime.uncertainty_analysis(
        (),
        medium_threshold=0.5,
        low_threshold=0.8,
    ) == {
        "uncertainty_level": "high",
        "average_confidence": 0.0,
        "confidence_std": 0.0,
    }
    high_confidence = (runtime.ValidatedDetection(0.9, None),)
    low_confidence = (runtime.ValidatedDetection(0.2, None),)
    assert runtime.uncertainty_analysis(
        high_confidence,
        medium_threshold=0.5,
        low_threshold=0.8,
    )["uncertainty_level"] == "low"
    assert runtime.uncertainty_analysis(
        low_confidence,
        medium_threshold=0.5,
        low_threshold=0.8,
    )["uncertainty_level"] == "high"


@pytest.mark.parametrize(
    ("detections", "error", "message"),
    [
        ("bad", TypeError, "sequence"),
        ([1], TypeError, "mapping"),
        ([{"confidence": True}], TypeError, "finite number"),
        ([{"confidence": "bad"}], TypeError, "finite number"),
        ([{"confidence": float("inf")}], ValueError, "finite"),
        ([{"confidence": 2}], ValueError, "between 0 and 1"),
        ([{"bbox": "bad"}], ValueError, "four"),
        ([{"bbox": [1, 2, 3]}], ValueError, "four"),
        ([{"bbox": [1, 2, "bad", 4]}], TypeError, "finite number"),
        ([{"bbox": [1, 1, 1, 2]}], ValueError, "positive area"),
        ([{"bbox": [4, 1, 2, 3]}], ValueError, "positive area"),
    ],
)
def test_normalize_detections_rejects_invalid_records(detections, error, message):
    with pytest.raises(error, match=message):
        runtime.normalize_detections(detections, (10, 10, 3))


def test_true_gradcam_supports_channel_first_and_last_target_scores():
    image = np.full((12, 18, 3), 100, dtype=np.uint8)
    first = _FakeYolo(network=_TinyNetwork())
    channel_first = runtime.generate_gradcam(
        first,
        image,
        image_size=16,
        device="cpu",
        target_layer="conv",
        target_class=1,
    )
    last = _FakeYolo(network=_TinyNetwork(transpose_output=True))
    channel_last = runtime.generate_gradcam(
        last,
        image,
        image_size=16,
        device="cpu",
        target_layer=None,
        target_class=1,
    )
    assert channel_first.shape == image.shape[:2]
    assert channel_last.shape == image.shape[:2]
    assert np.isfinite(channel_first).all()
    assert np.isfinite(channel_last).all()


def test_true_gradcam_handles_grayscale_and_bgra_images():
    yolo = _FakeYolo()
    for image in (
        np.full((8, 9), 100, dtype=np.uint8),
        np.full((8, 9, 1), 100, dtype=np.uint8),
        np.full((8, 9, 4), 100, dtype=np.uint8),
    ):
        result = runtime.generate_gradcam(
            yolo,
            image,
            image_size=8,
            device="cpu",
            target_layer=None,
            target_class=None,
        )
        assert result.shape == (8, 9)


class _NoConv(nn.Module):
    def forward(self, tensor):
        return tensor.mean(dim=(-1, -2), keepdim=True)


class _DetachedOutput(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 1)

    def forward(self, tensor):
        return self.conv(tensor).detach()


class _NonDifferentiableTarget(nn.Module):
    def forward(self, tensor):
        return tensor.detach()


class _MissingTargetGradient(nn.Module):
    def __init__(self):
        super().__init__()
        self.target = _NonDifferentiableTarget()
        self.bias = nn.Parameter(torch.ones(1))

    def forward(self, tensor):
        detached = self.target(tensor)
        return detached.mean(dim=(-1, -2), keepdim=True) + self.bias


@pytest.mark.parametrize(
    ("model", "layer", "target_class", "error", "message"),
    [
        (object(), None, None, TypeError, "PyTorch"),
        (_NoConv(), None, None, ValueError, "convolution"),
        (_TinyNetwork(), "", None, ValueError, "must not be empty"),
        (_TinyNetwork(), "missing", None, ValueError, "does not exist"),
        (_TinyNetwork(), "conv", 99, ValueError, "outside"),
        (_DetachedOutput(), "conv", None, RuntimeError, "differentiable"),
    ],
)
def test_true_gradcam_rejects_unsupported_models(model, layer, target_class, error, message):
    with pytest.raises(error, match=message):
        runtime.generate_gradcam(
            SimpleNamespace(model=model),
            np.zeros((8, 8, 3), dtype=np.uint8),
            image_size=8,
            device="cpu",
            target_layer=layer,
            target_class=target_class,
        )


def test_gradcam_internal_helpers_reject_invalid_activation_contract():
    with pytest.raises(RuntimeError, match="four-dimensional"):
        runtime._compute_gradcam(
            torch.zeros((1, 2, 3)),
            torch.zeros((1, 2, 3)),
            (4, 4),
        )
    assert runtime._first_tensor({"a": [None, torch.ones(1)]}) is not None
    assert list(runtime._iter_tensors(())) == []
    assert list(runtime._iter_tensors([torch.ones(1)]))
    with pytest.raises(RuntimeError, match="differentiable"):
        runtime._extract_target_score({"a": torch.ones(1)}, None)
    channel_first = torch.arange(60.0, requires_grad=True).reshape(1, 6, 10)
    channel_last = torch.arange(60.0, requires_grad=True).reshape(1, 10, 6)
    classification = torch.arange(6.0, requires_grad=True).reshape(1, 6)
    assert runtime._extract_target_score(channel_first, 1) == channel_first[:, 5, :].max()
    assert runtime._extract_target_score(channel_last, 1) == channel_last[:, :, 5].max()
    assert runtime._extract_target_score(classification, 1) == classification[:, 5].max()
    with pytest.raises(RuntimeError, match="activations"):
        runtime.generate_gradcam(
            SimpleNamespace(model=_MissingTargetGradient()),
            np.zeros((8, 8, 3), dtype=np.uint8),
            image_size=8,
            device="cpu",
            target_layer="target",
            target_class=None,
        )
    capture = runtime._ActivationCapture(nn.Identity())
    try:
        capture._capture(nn.Identity(), (), object())
        assert capture.activation is None
    finally:
        capture.__exit__()
    with pytest.raises(ValueError, match="four finite"):
        runtime._clip_box([1, 2, 3], 10, 10)
    with pytest.raises(ValueError, match="finite values"):
        runtime._normalized_map([0.0, float("nan")])


def test_detection_maps_clip_filter_and_ignore_degenerate_boxes():
    boxes = _Boxes(
        xyxy=[[-4, -4, 5, 5], [8, 8, 6, 6], [20, 20, 30, 30]],
        conf=[0.5, 0.8, 0.9],
        cls=[1, 2, 1],
    )
    result = SimpleNamespace(boxes=boxes)
    heatmap = runtime.detection_heatmap((10, 10, 3), result, target_class=1)
    attention = runtime.detection_attention_map(
        (10, 10, 3),
        result,
        sigma_scale=0.35,
    )
    assert heatmap.shape == (10, 10)
    assert attention.shape == (10, 10)
    assert heatmap.max() == pytest.approx(1.0)
    assert attention.max() == pytest.approx(1.0)
    assert runtime.detection_heatmap(
        (10, 10, 3),
        SimpleNamespace(boxes=None),
    ).sum() == 0
    tensor_boxes = SimpleNamespace(
        xyxy=torch.tensor([[1.0, 1.0, 4.0, 4.0]], requires_grad=True),
        conf=torch.tensor([0.5], requires_grad=True),
        cls=torch.tensor([0.0], requires_grad=True),
    )
    assert runtime.detection_heatmap(
        (10, 10, 3),
        SimpleNamespace(boxes=tensor_boxes),
    ).max() == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("boxes", "message"),
    [
        (SimpleNamespace(xyxy=None, conf=[0.5], cls=[0]), "xyxy is missing"),
        (_Boxes(xyxy=[[1, 2, 3]], conf=[0.5], cls=[0]), "shape"),
        (_Boxes(xyxy=[[1, 2, 3, 4]], conf=[], cls=[]), "equal lengths"),
        (_Boxes(conf=[2]), "between 0 and 1"),
        (_Boxes(cls=[0.5]), "non-negative integer"),
        (_Boxes(cls=[-1]), "non-negative integer"),
        (_Boxes(xyxy=[[1, 2, float("nan"), 4]]), "finite numeric"),
    ],
)
def test_detection_maps_reject_corrupt_result_contracts(boxes, message):
    with pytest.raises(ValueError, match=message):
        runtime.detection_heatmap(
            (10, 10, 3),
            SimpleNamespace(boxes=boxes),
        )


def test_overlay_map_handles_all_image_channels_and_zero_map():
    heatmap = np.array([[0.0, 1.0], [0.5, 0.0]], dtype=np.float32)
    for image in (
        np.zeros((2, 2), dtype=np.uint8),
        np.zeros((2, 2, 1), dtype=np.uint8),
        np.zeros((2, 2, 3), dtype=np.uint8),
        np.zeros((2, 2, 4), dtype=np.uint8),
    ):
        overlay = runtime.overlay_map(
            image,
            heatmap,
            alpha=0.4,
            colormap=cv2.COLORMAP_JET,
        )
        assert overlay.shape == (2, 2, 3)
    color = np.zeros((2, 2, 3), dtype=np.uint8)
    assert np.array_equal(
        runtime.overlay_map(
            color,
            np.zeros((2, 2), dtype=np.float32),
            alpha=0.4,
            colormap=cv2.COLORMAP_JET,
        ),
        color,
    )


@pytest.mark.parametrize(
    "heatmap",
    [np.zeros((3, 2)), np.full((2, 2), np.nan)],
)
def test_overlay_map_rejects_invalid_heatmap(heatmap):
    with pytest.raises(ValueError, match="heatmap"):
        runtime.overlay_map(
            np.zeros((2, 2, 3), dtype=np.uint8),
            heatmap,
            alpha=0.4,
            colormap=cv2.COLORMAP_JET,
        )


def test_output_path_resolution_and_atomic_write(tmp_path):
    source = tmp_path / "input.unknown"
    default = runtime.resolve_output_path(source, None, tmp_path / "out", "gradcam")
    assert default == tmp_path / "out" / "gradcam_input.png"
    explicit = runtime.resolve_output_path(source, tmp_path / "custom.JPG", tmp_path, "ignored")
    assert explicit.suffix == ".JPG"
    image = np.zeros((3, 4, 3), dtype=np.uint8)
    runtime.atomic_write_image(explicit, image)
    assert cv2.imread(str(explicit)).shape == image.shape
    assert not list(explicit.parent.glob(f".{explicit.stem}.*{explicit.suffix}"))


@pytest.mark.parametrize("output", ["", "output", "output.txt"])
def test_output_path_rejects_invalid_explicit_paths(tmp_path, output):
    with pytest.raises(ValueError, match="output_path|Unsupported"):
        runtime.resolve_output_path(tmp_path / "input.png", output, tmp_path, "x")


def test_atomic_write_rejects_encoder_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime.cv2, "imencode", lambda *_args: (False, None))
    with pytest.raises(OSError, match="encode"):
        runtime.atomic_write_image(tmp_path / "out.png", np.zeros((2, 2, 3), dtype=np.uint8))


def test_explainer_validates_constructor_and_factory_failures(tmp_path):
    with pytest.raises(ValueError, match="model_path"):
        ModelExplainer("", cfg=_config(tmp_path), model_factory=lambda _path: object())
    with pytest.raises(ValueError, match="target_layer"):
        ModelExplainer("model.pt", target_layer="", cfg=_config(tmp_path), model_factory=lambda _path: object())
    with pytest.raises(RuntimeError, match="load"):
        ModelExplainer(
            "model.pt",
            cfg=_config(tmp_path),
            model_factory=lambda _path: (_ for _ in ()).throw(RuntimeError("load")),
        )
    class FakeRuntime:
        def __init__(self, _cfg) -> None:
            self.loaded = []
            self.released = False

        def load(self, path) -> None:
            self.loaded.append(path)

        def release(self) -> None:
            self.released = True

    runtime_instance = FakeRuntime(None)
    loaded = ModelExplainer._default_model_factory(
        "model.pt",
        runtime_factory=lambda _cfg: runtime_instance,
    )
    assert loaded is runtime_instance
    assert runtime_instance.loaded == ["model.pt"]

    failing = FakeRuntime(None)
    failing.load = lambda _path: (_ for _ in ()).throw(RuntimeError("load"))
    with pytest.raises(RuntimeError, match="load"):
        ModelExplainer._default_model_factory(
            "model.pt",
            runtime_factory=lambda _cfg: failing,
        )
    assert failing.released is True


def test_explainer_default_runtime_uses_policy_and_closes(tmp_path):
    config = _config(tmp_path)

    class FakeRuntime:
        def __init__(self, runtime_config):
            self.config = runtime_config
            self.active_model_path = "policy-model.engine"
            self.loaded = []
            self.predict_calls = []
            self.closed = False

        def load(self, path):
            self.loaded.append(path)

        def predict(self, image, **kwargs):
            self.predict_calls.append((image, kwargs))
            return [SimpleNamespace(boxes=_Boxes())]

        def close(self):
            self.closed = True

        release = close

    runtime_instance = FakeRuntime(config)
    explainer = create_model_explainer(
        None,
        cfg=config,
        runtime_factory=lambda runtime_config: (
            runtime_instance
            if runtime_config is config
            else pytest.fail("unexpected runtime config")
        ),
    )

    assert runtime_instance.loaded == [None]
    assert explainer.model_path == "policy-model.engine"
    explainer._predict_first(np.zeros((8, 8, 3), dtype=np.uint8))
    assert "device" not in runtime_instance.predict_calls[0][1]

    explainer.close()
    assert runtime_instance.closed is True


class _FalseyLogger(logging.Logger):
    def __bool__(self):
        return False


def test_factory_logger_explanation_and_result_contract(tmp_path):
    logger = _FalseyLogger("test")
    fake = _FakeYolo()
    explainer = create_model_explainer(
        "model.pt",
        logger,
        "conv",
        cfg=_config(tmp_path),
        model_factory=lambda path: fake if path == "model.pt" else None,
    )
    assert explainer.logger is logger
    result = explainer.explain_model_decision(
        np.zeros((10, 20, 3), dtype=np.uint8),
        [{"confidence": 0.8, "bbox": [1, 1, 11, 6]}],
        model=SimpleNamespace(),
    )
    assert result["total_predictions"] == 1
    assert result["model_backend"] == "SimpleNamespace"
    assert result["image_size"] == {"width": 20, "height": 10}
    assert isinstance(ExplanationResult().feature_importance, type(None))
    assert explainer.get_statistics()["success_rate"] == 1.0


def test_failed_decision_is_counted_and_reset(tmp_path):
    explainer = ModelExplainer(
        "model.pt",
        cfg=_config(tmp_path),
        model_factory=lambda _path: _FakeYolo(),
    )
    with pytest.raises(TypeError):
        explainer.explain_model_decision(
            np.zeros((4, 4, 3), dtype=np.uint8),
            [object()],
        )
    assert explainer.get_statistics()["failed_operations"] == 1
    explainer.reset_statistics()
    assert explainer.get_statistics()["failed_operations"] == 0
    assert explainer.get_statistics()["success_rate"] == 0.0


def test_generate_gradcam_true_path_and_attention_map(tmp_path):
    source = tmp_path / "input.png"
    _write_image(source)
    fake = _FakeYolo()
    explainer = ModelExplainer(
        "model.pt",
        target_layer="conv",
        cfg=_config(tmp_path),
        model_factory=lambda _path: fake,
    )
    gradcam_path = explainer.generate_gradcam(str(source), str(tmp_path / "gradcam.png"), target_class=1)
    attention_path = explainer.generate_attention_map(str(source), blur_kernel=0)
    assert gradcam_path == str(tmp_path / "gradcam.png")
    assert Path(attention_path).is_file()
    assert fake.predict_calls[0][1] == {
        "conf": 0.25,
        "iou": 0.45,
        "imgsz": 16,
        "device": "cpu",
        "verbose": False,
    }
    stats = explainer.get_statistics()
    assert stats["gradcam_generated"] == 1
    assert stats["attention_maps_generated"] == 1
    assert stats["success_rate"] == 1.0


def test_gradcam_falls_back_to_detection_heatmap(tmp_path):
    source = tmp_path / "input.png"
    _write_image(source)
    fake = _FakeYolo(network=object())
    explainer = ModelExplainer(
        "model.pt",
        cfg=_config(tmp_path, fallback_to_detection_heatmap=True),
        model_factory=lambda _path: fake,
    )
    output = explainer.generate_gradcam(str(source), target_class=1)
    assert Path(output).is_file()
    assert explainer.get_statistics()["gradcam_fallbacks"] == 1


def test_visualization_failures_return_none_and_are_counted(tmp_path, monkeypatch):
    source = tmp_path / "input.png"
    _write_image(source)
    gradcam = ModelExplainer(
        "model.pt",
        cfg=_config(tmp_path, fallback_to_detection_heatmap=False),
        model_factory=lambda _path: _FakeYolo(network=object()),
    )
    assert gradcam.generate_gradcam(str(source)) is None
    attention = ModelExplainer(
        "model.pt",
        cfg=_config(tmp_path),
        model_factory=lambda _path: _FakeYolo(prediction_error=RuntimeError("predict")),
    )
    assert attention.generate_attention_map(str(source)) is None
    writer = ModelExplainer(
        "model.pt",
        cfg=_config(tmp_path),
        model_factory=lambda _path: _FakeYolo(),
    )
    monkeypatch.setattr(explainer_module, "atomic_write_image", lambda *_args: (_ for _ in ()).throw(OSError("write")))
    assert writer.generate_attention_map(str(source)) is None
    assert gradcam.get_statistics()["failed_operations"] == 1
    assert attention.get_statistics()["failed_operations"] == 1
    assert writer.get_statistics()["failed_operations"] == 1


@pytest.mark.parametrize("results", [[], "bad", object()])
def test_empty_or_invalid_prediction_results_fail_cleanly(tmp_path, results):
    source = tmp_path / "input.png"
    _write_image(source)
    explainer = ModelExplainer(
        "model.pt",
        cfg=_config(tmp_path),
        model_factory=lambda _path: _FakeYolo(results=results),
    )
    assert explainer.generate_attention_map(str(source)) is None


def test_validation_errors_do_not_start_visualization_attempts(tmp_path):
    explainer = ModelExplainer(
        "model.pt",
        cfg=_config(tmp_path),
        model_factory=lambda _path: _FakeYolo(),
    )
    with pytest.raises(FileNotFoundError):
        explainer.generate_gradcam(str(tmp_path / "missing.png"))
    source = tmp_path / "input.png"
    _write_image(source)
    with pytest.raises(TypeError):
        explainer.generate_gradcam(str(source), target_class=True)
    with pytest.raises(ValueError):
        explainer.generate_attention_map(str(source), blur_kernel=2)
    stats = explainer.get_statistics()
    assert stats["gradcam_attempts"] == 0
    assert stats["attention_map_attempts"] == 0


def test_close_context_and_closed_contracts(tmp_path, caplog):
    fake = _FakeYolo(close_error=RuntimeError("close"))
    explainer = ModelExplainer(
        "model.pt",
        cfg=_config(tmp_path),
        model_factory=lambda _path: fake,
    )
    with caplog.at_level(logging.ERROR):
        explainer.close()
    explainer.close()
    assert fake.closed
    assert "Failed to close" in caplog.text
    assert explainer.get_statistics()["closed"] is True
    with pytest.raises(RuntimeError, match="closed"):
        explainer.reset_statistics()
    with pytest.raises(RuntimeError, match="closed"):
        explainer.__enter__()
    with pytest.raises(RuntimeError, match="closed"):
        explainer.explain_model_decision(np.zeros((2, 2, 3), dtype=np.uint8), [])

    clean = _FakeYolo()
    with ModelExplainer(
        "model.pt",
        cfg=_config(tmp_path),
        model_factory=lambda _path: clean,
    ) as managed:
        assert managed.get_statistics()["closed"] is False
    assert clean.closed
    no_closer = ModelExplainer(
        "model.pt",
        cfg=_config(tmp_path),
        model_factory=lambda _path: object(),
    )
    no_closer.close()
    assert no_closer.get_statistics()["closed"] is True
