from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

import yolov8.models.experimental as facade
import yolov8.models.experimental_loading as loading
import yolov8.models.experimental_nms as nms_module
from yolov8.models.experimental_config import ExperimentalModelSettings
from yolov8.models.experimental_layers import (
    CrossConv,
    Ensemble,
    MixConv2d,
    Sum,
)
from yolov8.models.experimental_loading import (
    LegacyDependencyError,
    attempt_load,
    attempt_load_YOLOv5,
    resolve_model_family,
)
from yolov8.models.experimental_nms import (
    End2End,
    ONNX_ORT,
    ONNX_TRT,
    ORT_NMS,
    TRT_NMS,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATHS = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)
BASE_CONFIG = {
    "default_model_family": "yolov8",
    "legacy_default_stride": 32.0,
    "nms_max_detections": 5,
    "nms_iou_threshold": 0.5,
    "nms_score_threshold": 0.25,
    "nms_max_wh": 640.0,
    "default_num_classes": 2,
}


def config(**overrides):
    return {"model_experimental": {**BASE_CONFIG, **overrides}}


class PredictionModel(nn.Module):
    def __init__(self, prediction: torch.Tensor, *, direct: bool = False):
        super().__init__()
        self.register_buffer("prediction", prediction)
        self.direct = direct

    def forward(self, _inputs, _augment=False):
        if self.direct:
            return self.prediction
        return self.prediction, None


class DummyDetect(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.anchor_grid = torch.ones(1)
        self.nl = 2
        self.inplace = False

    def forward(self, inputs):
        return inputs


class LegacyModel(nn.Module):
    def __init__(
        self,
        *,
        nc: int = 2,
        names=None,
        stride=None,
    ):
        super().__init__()
        self.detect = DummyDetect()
        self.activation = nn.ReLU()
        self.names = ["a", "b"] if names is None else names
        self.nc = nc
        self.yaml = {"nc": nc}
        self.fused = False
        if stride is not None:
            self.stride = torch.tensor([float(stride)])

    def fuse(self):
        self.fused = True
        return self

    def forward(self, inputs, _augment=False):
        return inputs.unsqueeze(1), None


class Detector(nn.Module):
    def __init__(self, prediction, *, sequence=True, empty=False):
        super().__init__()
        self.model = nn.ModuleList([nn.Identity()])
        self.register_buffer("prediction", prediction)
        self.sequence = sequence
        self.empty = empty

    def forward(self, _inputs):
        if self.empty:
            return ()
        return (self.prediction, None) if self.sequence else self.prediction


def test_model_experimental_configuration_is_synchronized() -> None:
    sections = []
    for relative_path in CONFIG_PATHS:
        payload = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        sections.append(payload["model_experimental"])
    assert all(section == sections[0] for section in sections)
    settings = ExperimentalModelSettings.from_config(
        {"model_experimental": sections[0]}
    )
    assert settings.default_model_family == "yolov8"
    assert settings.nms_max_detections == 100
    assert settings.default_num_classes == 80


def test_settings_parse_flat_getter_and_keyword_only_sources() -> None:
    expected = ExperimentalModelSettings.from_config(config())
    flat = {
        f"model_experimental.{key}": value
        for key, value in BASE_CONFIG.items()
    }

    class Getter:
        def get(self, key, default):
            return flat.get(key, default)

    class KeywordGetter:
        def get(self, key, *, default):
            return flat.get(key, default)

    assert ExperimentalModelSettings.from_config(flat) == expected
    assert ExperimentalModelSettings.from_config(Getter()) == expected
    assert ExperimentalModelSettings.from_config(KeywordGetter()) == expected


@pytest.mark.parametrize(
    ("key", "value"),
    (
        ("default_model_family", "unknown"),
        ("legacy_default_stride", -1),
        ("legacy_default_stride", 0),
        ("legacy_default_stride", object()),
        ("nms_max_detections", 0),
        ("nms_max_detections", True),
        ("nms_max_detections", object()),
        ("nms_iou_threshold", 1.1),
        ("nms_iou_threshold", True),
        ("nms_score_threshold", -0.1),
        ("nms_max_wh", float("nan")),
        ("default_num_classes", 1.5),
    ),
)
def test_settings_reject_invalid_values(key, value) -> None:
    with pytest.raises(ValueError):
        ExperimentalModelSettings.from_config(config(**{key: value}))


def test_settings_reject_missing_and_invalid_source() -> None:
    payload = config()
    del payload["model_experimental"]["default_model_family"]
    with pytest.raises(ValueError, match="Missing experimental model config"):
        ExperimentalModelSettings.from_config(payload)
    with pytest.raises(TypeError, match=r"provide get\(\)"):
        ExperimentalModelSettings.from_config(object())


def test_facade_exports_are_stable() -> None:
    assert facade.yolo_name == "yolov8"
    assert facade.Sum is Sum
    assert facade.ORT_NMS is ORT_NMS
    assert facade.attempt_load_YOLOV9 is facade.attempt_load_YOLOv9
    assert set(facade.__all__) >= {
        "attempt_load",
        "attempt_load_YOLOv5",
        "attempt_load_YOLOv7",
        "attempt_load_YOLOv9",
    }


def test_sum_unweighted_weighted_and_gradient() -> None:
    tensors = [
        torch.ones(2, requires_grad=True),
        torch.full((2,), 2.0, requires_grad=True),
        torch.full((2,), 3.0, requires_grad=True),
    ]
    assert torch.equal(Sum(3)(tensors), torch.full((2,), 6.0))
    weighted = Sum(3, weight=True)
    result = weighted(tensors)
    result.sum().backward()
    assert result.shape == (2,)
    assert weighted.w.grad is not None


@pytest.mark.parametrize(
    ("factory", "error_type"),
    (
        (lambda: Sum(0), ValueError),
        (lambda: Sum(1), ValueError),
        (lambda: Sum(2, weight=1), TypeError),
    ),
)
def test_sum_constructor_validation(factory, error_type) -> None:
    with pytest.raises(error_type):
        factory()


def test_sum_input_validation() -> None:
    layer = Sum(2)
    with pytest.raises(ValueError, match="exactly"):
        layer([torch.ones(1)])
    with pytest.raises(TypeError, match="tensors"):
        layer([torch.ones(1), 2])


def test_mixconv_equal_and_equal_parameter_allocations() -> None:
    equal = MixConv2d(4, 5, k=(1, 3), equal_ch=True).eval()
    proportional = MixConv2d(4, 7, k=(1, 3, 5), equal_ch=False).eval()
    under_allocated = MixConv2d(4, 5, k=(1, 1), equal_ch=False).eval()
    inputs = torch.randn(2, 4, 8, 8)
    assert equal(inputs).shape == (2, 5, 8, 8)
    assert proportional(inputs).shape == (2, 7, 8, 8)
    assert under_allocated(inputs).shape == (2, 5, 8, 8)
    assert sum(module.out_channels for module in proportional.m) == 7


def test_mixconv_residual_single_kernel_and_stride_paths() -> None:
    inputs = torch.randn(2, 4, 8, 8)
    residual = MixConv2d(4, 4, k=3).eval()
    downsample = MixConv2d(4, 6, k=(1, 3), s=2).eval()
    assert residual.add
    assert residual(inputs).shape == inputs.shape
    assert not downsample.add
    assert downsample(inputs).shape == (2, 6, 4, 4)


@pytest.mark.parametrize(
    "factory",
    (
        lambda: MixConv2d(0, 2),
        lambda: MixConv2d(2, 0),
        lambda: MixConv2d(2, 2, k=()),
        lambda: MixConv2d(2, 2, k=(2,)),
        lambda: MixConv2d(2, 1, k=(1, 3)),
        lambda: MixConv2d(2, 2, equal_ch=1),
    ),
)
def test_mixconv_constructor_validation(factory) -> None:
    with pytest.raises((TypeError, ValueError)):
        factory()


def test_mixconv_input_validation() -> None:
    layer = MixConv2d(2, 2)
    for value in (torch.ones(2, 2), "tensor"):
        with pytest.raises(ValueError):
            layer(value)


def test_crossconv_residual_and_downsample_paths() -> None:
    inputs = torch.randn(2, 4, 8, 8)
    residual = CrossConv(4, 4, shortcut=True).eval()
    downsample = CrossConv(4, 6, s=2).eval()
    assert residual(inputs).shape == inputs.shape
    assert downsample(inputs).shape == (2, 6, 4, 4)


@pytest.mark.parametrize(
    "factory",
    (
        lambda: CrossConv(0, 2),
        lambda: CrossConv(2, 2, e=0),
        lambda: CrossConv(2, 3, g=2),
        lambda: CrossConv(2, 2, shortcut=1),
    ),
)
def test_crossconv_validation(factory) -> None:
    with pytest.raises((TypeError, ValueError)):
        factory()


def test_ensemble_concatenates_tuple_and_direct_predictions() -> None:
    ensemble = Ensemble(
        [
            PredictionModel(torch.ones(2, 1, 4)),
            PredictionModel(torch.zeros(2, 2, 4), direct=True),
        ]
    )
    predictions, training = ensemble(torch.randn(2, 3), augment=True)
    assert predictions.shape == (2, 3, 4)
    assert training is None


def test_ensemble_rejects_empty_non_tensor_and_incompatible_outputs() -> None:
    with pytest.raises(RuntimeError, match="empty"):
        Ensemble()(torch.ones(1))
    non_tensor = Ensemble([PredictionModel(torch.ones(1, 1, 2))])
    non_tensor[0].forward = lambda *_args: "bad"
    with pytest.raises(TypeError, match="tensor"):
        non_tensor(torch.ones(1))
    bad_rank = Ensemble([PredictionModel(torch.ones(2))])
    with pytest.raises(ValueError, match="candidate"):
        bad_rank(torch.ones(1))
    incompatible = Ensemble(
        [
            PredictionModel(torch.ones(1, 1, 2)),
            PredictionModel(torch.ones(2, 1, 3)),
        ]
    )
    with pytest.raises(ValueError, match="incompatible"):
        incompatible(torch.ones(1))


def test_ort_nms_is_deterministic_and_suppresses_overlap() -> None:
    boxes = torch.tensor(
        [[[0.0, 0.0, 2.0, 2.0], [0.1, 0.1, 2.1, 2.1], [5, 5, 6, 6]]]
    )
    scores = torch.tensor([[[0.9, 0.8, 0.7]]])
    arguments = (
        torch.tensor([5]),
        torch.tensor([0.5]),
        torch.tensor([0.25]),
    )
    first = ORT_NMS.apply(boxes, scores, *arguments)
    second = ORT_NMS.apply(boxes, scores, *arguments)
    assert torch.equal(first, second)
    assert first.tolist() == [[0, 0, 0], [0, 0, 2]]


def test_ort_nms_handles_empty_and_validates_inputs() -> None:
    boxes = torch.zeros(1, 2, 4)
    scores = torch.zeros(1, 1, 2)
    selected = ORT_NMS.apply(
        boxes,
        scores,
        torch.tensor([1]),
        torch.tensor([0.5]),
        torch.tensor([0.5]),
    )
    assert selected.shape == (0, 3)
    with pytest.raises(ValueError, match="shape"):
        ORT_NMS.apply(
            torch.zeros(1, 2, 3),
            scores,
            torch.tensor([1]),
            torch.tensor([0.5]),
            torch.tensor([0.5]),
        )
    with pytest.raises(ValueError, match="one value"):
        ORT_NMS.apply(
            boxes,
            scores,
            torch.tensor([1, 2]),
            torch.tensor([0.5]),
            torch.tensor([0.5]),
        )
    with pytest.raises(ValueError, match="3D"):
        ORT_NMS.apply(
            boxes,
            torch.zeros(1, 2),
            1,
            0.5,
            0.5,
        )
    with pytest.raises(ValueError, match="incompatible"):
        ORT_NMS.apply(
            boxes,
            torch.zeros(2, 1, 3),
            1,
            0.5,
            0.5,
        )
    with pytest.raises(ValueError, match="positive integer"):
        ORT_NMS.apply(boxes, scores, 1.5, 0.5, 0.5)
    assert nms_module._nms(
        torch.empty(0, 4),
        torch.empty(0),
        0.5,
        1,
    ).numel() == 0


def test_trt_nms_outputs_fixed_device_safe_tensors() -> None:
    boxes = torch.tensor(
        [[[1.0, 1.0, 2.0, 2.0], [1.1, 1.1, 2.0, 2.0], [5, 5, 1, 1]]]
    )
    scores = torch.tensor([[[0.9], [0.8], [0.7]]])
    outputs = TRT_NMS.apply(boxes, scores, -1, 1, 0.5, 2, "1", 0, 0.25)
    num_det, det_boxes, det_scores, det_classes = outputs
    assert num_det.tolist() == [[2]]
    assert det_boxes.shape == (1, 2, 4)
    assert det_scores.shape == (1, 2)
    assert det_classes.tolist() == [[0, 0]]
    assert all(output.device == boxes.device for output in outputs)


def test_trt_nms_activation_background_empty_and_validation() -> None:
    boxes = torch.tensor([[[1.0, 1.0, 2.0, 2.0]]])
    scores = torch.tensor([[[-0.1, 3.0]]])
    outputs = TRT_NMS.apply(boxes, scores, 1, 1, 0.5, 2, "1", 1, 0.4)
    assert outputs[0].item() == 1
    assert outputs[3][0, 0].item() == 0
    low_scores = torch.full_like(scores, 0.1)
    empty = TRT_NMS.apply(
        boxes,
        low_scores,
        -1,
        1,
        0.5,
        2,
        "1",
        0,
        0.9,
    )
    assert empty[0].item() == 0
    with pytest.raises(ValueError, match="shape"):
        TRT_NMS.apply(
            boxes,
            torch.ones(1, 2),
            -1,
            1,
            0.5,
            2,
            "1",
            0,
            0.2,
        )
    with pytest.raises(ValueError, match="score_activation"):
        TRT_NMS.apply(boxes, scores, -1, 1, 0.5, 2, "1", 2, 0.2)
    with pytest.raises(ValueError, match="box_coding"):
        TRT_NMS.apply(boxes, scores, -1, 3, 0.5, 2, "1", 0, 0.2)
    with pytest.raises(ValueError, match="positive integer"):
        TRT_NMS.apply(boxes, scores, -1, 1, 0.5, 1.5, "1", 0, 0.2)


class FakeGraph:
    def __init__(self):
        self.calls = []

    def op(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))
        if kwargs.get("outputs") == 4:
            return ("nums", "boxes", "scores", "classes")
        return "selected"


def test_nms_symbolic_contracts() -> None:
    graph = FakeGraph()
    assert (
        ORT_NMS.symbolic(graph, "b", "s", "m", "i", "t") == "selected"
    )
    assert graph.calls[-1][0] == "NonMaxSuppression"
    outputs = TRT_NMS.symbolic(
        graph,
        "b",
        "s",
        -1,
        1,
        0.5,
        100,
        "1",
        0,
        0.25,
    )
    assert outputs == ("nums", "boxes", "scores", "classes")
    assert graph.calls[-1][0] == "TRT::EfficientNMS_TRT"


def test_onnx_ort_multiclass_is_non_mutating() -> None:
    wrapper = ONNX_ORT(n_classes=2, config=config())
    predictions = torch.tensor(
        [
            [
                [1.0, 1.0, 2.0, 2.0, 0.9, 0.8, 0.1],
                [5.0, 5.0, 1.0, 1.0, 0.8, 0.1, 0.9],
            ]
        ]
    )
    original = predictions.clone()
    output = wrapper(predictions)
    assert output.shape == (2, 7)
    assert set(output[:, 5].tolist()) == {0.0, 1.0}
    assert torch.equal(predictions, original)


def test_onnx_ort_single_class_empty_and_validation() -> None:
    wrapper = ONNX_ORT(
        n_classes=1,
        score_thres=0.95,
        config=config(),
    )
    predictions = torch.tensor([[[1.0, 1.0, 2.0, 2.0, 0.5]]])
    assert wrapper(predictions).shape == (0, 7)
    with pytest.raises(ValueError, match="shape"):
        wrapper(torch.ones(2, 5))
    multiclass = ONNX_ORT(n_classes=3, config=config())
    with pytest.raises(ValueError, match="class count"):
        multiclass(torch.ones(1, 1, 6))


@pytest.mark.parametrize(
    "factory",
    (
        lambda: ONNX_ORT(max_obj=0, config=config()),
        lambda: ONNX_ORT(iou_thres=2, config=config()),
        lambda: ONNX_ORT(iou_thres=object(), config=config()),
        lambda: ONNX_ORT(iou_thres=True, config=config()),
        lambda: ONNX_ORT(n_classes=0, config=config()),
        lambda: ONNX_TRT(max_wh=640, config=config()),
        lambda: ONNX_TRT(score_thres=-1, config=config()),
    ),
)
def test_onnx_wrapper_constructor_validation(factory) -> None:
    with pytest.raises(ValueError):
        factory()


def test_onnx_trt_shapes_and_non_mutating_input() -> None:
    wrapper = ONNX_TRT(n_classes=1, max_obj=3, config=config())
    predictions = torch.tensor(
        [[[1.0, 1.0, 2.0, 2.0, 0.9], [5, 5, 1, 1, 0.8]]]
    )
    original = predictions.clone()
    outputs = wrapper(predictions)
    assert outputs[0].item() == 2
    assert outputs[1].shape == (1, 3, 4)
    assert torch.equal(predictions, original)
    multiclass_predictions = torch.tensor(
        [[[1.0, 1.0, 2.0, 2.0, 0.9, 0.8, 0.7]]]
    )
    assert (
        ONNX_TRT(n_classes=2, config=config())(multiclass_predictions)[0].item()
        == 2
    )
    with pytest.raises(ValueError, match="shape"):
        wrapper(torch.ones(2, 5))
    with pytest.raises(ValueError, match="class count"):
        ONNX_TRT(n_classes=3, config=config())(torch.ones(1, 1, 6))


def test_end_to_end_ort_and_trt_paths() -> None:
    prediction = torch.tensor([[[1.0, 1.0, 2.0, 2.0, 0.9]]])
    trt_model = Detector(prediction)
    trt = End2End(
        trt_model,
        max_obj=2,
        n_classes=1,
        config=config(),
    )
    assert trt_model.model[-1].end2end
    assert trt(torch.ones(1))[0].item() == 1

    ort_model = Detector(prediction, sequence=False)
    ort = End2End(
        ort_model,
        max_wh=640,
        n_classes=1,
        config=config(),
    )
    assert ort(torch.ones(1)).shape == (1, 7)


def test_end_to_end_validation_and_output_contracts() -> None:
    prediction = torch.ones(1, 1, 5)
    with pytest.raises(TypeError, match="torch module"):
        End2End("model", config=config())
    for max_wh in ("wide", True):
        with pytest.raises(TypeError, match="max_wh"):
            End2End(Detector(prediction), max_wh=max_wh, config=config())

    missing_layers = nn.Identity()
    with pytest.raises(ValueError, match="layer sequence"):
        End2End(missing_layers, config=config())
    empty = Detector(prediction, empty=True)
    with pytest.raises(ValueError, match="empty"):
        End2End(empty, n_classes=1, config=config())(torch.ones(1))
    bad = Detector(prediction)
    bad.forward = lambda _inputs: "bad"
    with pytest.raises(TypeError, match="tensor"):
        End2End(bad, n_classes=1, config=config())(torch.ones(1))


class FakeGlo:
    def __init__(self, values):
        self.values = values

    def get_value(self, key):
        return self.values.get(key)


def test_resolve_model_family_explicit_global_and_fallback(monkeypatch) -> None:
    import yolov8.utils.glo_adapter as glo_adapter

    assert resolve_model_family("YOLOv5s", config=config()) == "yolov5"
    monkeypatch.setattr(
        glo_adapter,
        "get_glo",
        lambda: FakeGlo({"yoloname1": "yolo", "yoloname2": "v9"}),
    )
    assert resolve_model_family(config=config()) == "yolov9"
    monkeypatch.setattr(
        glo_adapter,
        "get_glo",
        lambda: FakeGlo({"yoloname": "unsupported"}),
    )
    assert resolve_model_family(config=config()) == "yolov8"
    with pytest.raises(ValueError, match="non-empty"):
        resolve_model_family("", config=config())
    with pytest.raises(ValueError, match="Unsupported"):
        resolve_model_family("unknown", config=config())


def test_legacy_dependency_errors_are_actionable(monkeypatch) -> None:
    monkeypatch.setattr(
        loading.importlib,
        "import_module",
        lambda _name: (_ for _ in ()).throw(ImportError("missing")),
    )
    with pytest.raises(LegacyDependencyError, match="yolocode"):
        loading._legacy_runtime("yolov5")
    with pytest.raises(ValueError, match="legacy"):
        loading._legacy_runtime("yolov8")


def test_legacy_runtime_resolves_downloader_and_model_types(monkeypatch) -> None:
    def downloader(source):
        return source

    downloads = SimpleNamespace(attempt_download=downloader)
    definitions = SimpleNamespace(Detect=DummyDetect, Model=LegacyModel)

    def fake_import(name):
        return downloads if name.endswith("google_utils") else definitions

    monkeypatch.setattr(loading.importlib, "import_module", fake_import)
    resolved_downloader, detect_types = loading._legacy_runtime("yolov7")
    assert resolved_downloader is downloader
    assert detect_types == (DummyDetect, LegacyModel)


def test_legacy_single_model_loading_is_safe_and_compatible(monkeypatch) -> None:
    model = LegacyModel(stride=None)
    calls = []

    monkeypatch.setattr(
        loading,
        "_legacy_runtime",
        lambda _family: (lambda source: source, (DummyDetect,)),
    )
    import yolov8.utils.security as security

    def fake_load(path, **kwargs):
        calls.append((path, kwargs))
        return {"ema": model}

    monkeypatch.setattr(security, "safe_torch_load", fake_load)
    loaded = attempt_load_YOLOv5(
        Path("model.pt"),
        device="cpu",
        inplace=True,
        fuse=True,
        config=config(),
    )
    assert loaded is model
    assert model.fused and not model.training
    assert model.stride.tolist() == [32.0]
    assert model.names == {0: "a", 1: "b"}
    assert isinstance(model.detect.anchor_grid, list)
    assert len(model.detect.anchor_grid) == 2
    assert model.detect.inplace
    assert calls[0][1]["weights_only"] is False
    assert calls[0][1]["map_location"] == "cpu"


def test_legacy_model_preparation_handles_direct_model_and_old_upsample() -> None:
    class NoReturnFuse(LegacyModel):
        def fuse(self):
            self.fused = True
            return None

    model = NoReturnFuse(stride=None)
    model.stride = torch.tensor([])
    model.upsample = nn.Upsample(scale_factor=2)
    delattr(model.upsample, "recompute_scale_factor")
    assert loading._checkpoint_model(model) is model
    prepared = loading._prepare_model(
        model,
        device="cpu",
        fuse=True,
        inplace=False,
        default_stride=32.0,
        detect_types=(),
    )
    assert prepared is model
    assert prepared.fused
    assert prepared.stride.tolist() == [32.0]
    assert prepared.upsample.recompute_scale_factor is None
    assert loading._stride_max(
        SimpleNamespace(stride=torch.tensor([]))
    ) == 0.0


def test_ensemble_finalization_tolerates_optional_metadata() -> None:
    first = nn.Identity()
    second = nn.Identity()
    first.stride = torch.tensor([8.0])
    second.stride = torch.tensor([16.0])
    ensemble = Ensemble([first, second])
    finalized = loading._finalize_ensemble(ensemble, ["a.pt", "b.pt"])
    assert finalized.stride.tolist() == [16.0]
    assert not hasattr(finalized, "names")


def test_legacy_ensemble_metadata_stride_and_validation(monkeypatch) -> None:
    models = {
        "a.pt": LegacyModel(stride=16),
        "b.pt": LegacyModel(stride=32),
    }
    monkeypatch.setattr(
        loading,
        "_legacy_runtime",
        lambda _family: (lambda _source: None, (DummyDetect,)),
    )
    import yolov8.utils.security as security

    monkeypatch.setattr(
        security,
        "safe_torch_load",
        lambda path, **_kwargs: {"model": models[path]},
    )
    ensemble = attempt_load_YOLOv5(
        ("a.pt", "b.pt"),
        fuse=False,
        config=config(),
    )
    assert isinstance(ensemble, Ensemble)
    assert ensemble.stride.tolist() == [32.0]
    assert ensemble.nc == 2
    assert ensemble.weights == ("a.pt", "b.pt")

    models["b.pt"].nc = 3
    with pytest.raises(ValueError, match="class counts"):
        attempt_load_YOLOv5(
            ["a.pt", "b.pt"],
            fuse=False,
            config=config(),
        )
    models["b.pt"].nc = 2
    models["b.pt"].names = {0: "x", 1: "y"}
    with pytest.raises(ValueError, match="class-name"):
        attempt_load_YOLOv5(
            ["a.pt", "b.pt"],
            fuse=False,
            config=config(),
        )


@pytest.mark.parametrize(
    "checkpoint",
    (
        object(),
        {},
        {"model": object()},
    ),
)
def test_legacy_checkpoint_validation(monkeypatch, checkpoint) -> None:
    monkeypatch.setattr(
        loading,
        "_legacy_runtime",
        lambda _family: (lambda source: source, ()),
    )
    import yolov8.utils.security as security

    monkeypatch.setattr(
        security,
        "safe_torch_load",
        lambda *_args, **_kwargs: checkpoint,
    )
    with pytest.raises((TypeError, ValueError)):
        attempt_load_YOLOv5("bad.pt", config=config())


@pytest.mark.parametrize(
    "weights",
    (
        [],
        3,
        ["valid.pt", 4],
    ),
)
def test_weight_source_validation(weights) -> None:
    with pytest.raises((TypeError, ValueError)):
        attempt_load(
            weights,
            family="yolov8",
            config=config(),
        )


def test_legacy_loader_validates_boolean_options_before_dependencies() -> None:
    with pytest.raises(TypeError, match="bool"):
        attempt_load_YOLOv5(
            "model.pt",
            inplace=1,
            config=config(),
        )


def test_current_loader_normalizes_tuple_and_device(monkeypatch) -> None:
    import yolov8.models.tasks as tasks

    captured = {}

    def fake_loader(weights, **kwargs):
        captured["weights"] = weights
        captured.update(kwargs)
        return "loaded"

    monkeypatch.setattr(tasks, "attempt_load_weights", fake_loader)
    result = attempt_load(
        ("a.pt", "b.pt"),
        map_location="cpu",
        family="yolov8",
        inplace=False,
        fuse=True,
        config=config(),
    )
    assert result == "loaded"
    assert captured == {
        "weights": ["a.pt", "b.pt"],
        "device": "cpu",
        "inplace": False,
        "fuse": True,
    }
    with pytest.raises(TypeError, match="bool"):
        attempt_load(
            "a.pt",
            family="yolov8",
            inplace=1,
            config=config(),
        )


@pytest.mark.parametrize(
    ("family", "attribute"),
    (
        ("yolov5", "attempt_load_YOLOv5"),
        ("yolov7", "attempt_load_YOLOv7"),
        ("yolov9", "attempt_load_YOLOv9"),
    ),
)
def test_attempt_load_dispatches_legacy_families(
    monkeypatch,
    family,
    attribute,
) -> None:
    monkeypatch.setattr(loading, attribute, lambda *_args, **_kwargs: family)
    assert attempt_load("model.pt", family=family, config=config()) == family


@pytest.mark.parametrize(
    ("function", "expected_family"),
    (
        (loading.attempt_load_YOLOv7, "yolov7"),
        (loading.attempt_load_YOLOv9, "yolov9"),
    ),
)
def test_named_legacy_loader_wrappers(monkeypatch, function, expected_family) -> None:
    monkeypatch.setattr(
        loading,
        "_load_legacy",
        lambda family, *_args, **_kwargs: family,
    )
    assert function("model.pt", config=config()) == expected_family
