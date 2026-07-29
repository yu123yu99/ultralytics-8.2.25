from __future__ import annotations

import builtins
import copy
import sys
from pathlib import Path
from types import ModuleType

import cv2
import numpy as np
import pytest
import yaml

from yolov8.data.embedding_features import (
    EmbeddingAnalysisCancelled,
    EmbeddingBackendUnavailable,
    EmbeddingFeatureExtractor,
)
from yolov8.data.embedding_visualizer import (
    EmbeddingVisualizer,
    OutlierResult,
    ReductionResult,
    analyze_outliers,
    detect_outliers,
    reduce_embeddings,
    reduce_to_2d,
)
from yolov8.data.embedding_visualizer_config import EmbeddingVisualizerSettings


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)
BASE_CONFIG = {
    "data": {
        "embedding_visualizer": {
            "recursive": True,
            "max_images": 20,
            "backend": "hog",
            "hog": {
                "image_size": 32,
                "cell_size": 8,
                "block_size": 16,
                "block_stride": 8,
                "bins": 9,
            },
            "torch": {
                "model": "resnet18",
                "device": "auto",
                "batch_size": 2,
                "input_size": 32,
                "pretrained": False,
                "allow_weight_download": False,
                "normalization_mean": [0.485, 0.456, 0.406],
                "normalization_std": [0.229, 0.224, 0.225],
            },
            "reduction": {
                "method": "pca",
                "random_seed": 42,
                "standardization_epsilon": 1.0e-8,
                "umap_n_neighbors": 3,
                "umap_n_jobs": 1,
                "umap_min_dist": 0.1,
                "tsne_perplexity": 3.0,
            },
            "outlier": {
                "contamination": 0.2,
                "neighbors": 3,
                "distance_std_multiplier": 2.0,
            },
            "max_error_records": 2,
            "ui": {"max_display_paths": 2},
        },
        "data_pipeline": {
            "image": {
                "extensions": [".jpg", ".png"],
            }
        },
    },
    "data_pipeline": {
        "image": {
            "extensions": [".jpg", ".png"],
        }
    },
}


def _config(**overrides):
    config = copy.deepcopy(BASE_CONFIG)
    section = config["data"]["embedding_visualizer"]
    for key, value in overrides.items():
        cursor = section
        parts = key.split("__")
        for part in parts[:-1]:
            cursor = cursor[part]
        cursor[parts[-1]] = value
    return config


def _write_image(path: Path, value: int = 127) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((24, 24, 3), value, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def _settings(**overrides) -> EmbeddingVisualizerSettings:
    return EmbeddingVisualizerSettings.from_config(_config(**overrides))


def test_embedding_configuration_is_synchronized_and_installed() -> None:
    sections = []
    for relative_path in CONFIG_FILES:
        document = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        sections.append(document["data"]["embedding_visualizer"])

    assert sections == [sections[0]] * len(sections)
    assert EmbeddingVisualizerSettings.from_config().reduction_method == "umap"
    assert _settings().backend == "hog"
    import umap

    assert umap.__version__


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_images": True},
        {"max_images": "bad"},
        {"backend": "cnn"},
        {"backend": 1},
        {"hog__image_size": 8},
        {"hog__cell_size": 6},
        {"hog__block_stride": 7},
        {"hog__bins": 0},
        {"torch__model": "resnet50"},
        {"torch__device": ""},
        {"recursive": 1},
        {"torch__pretrained": "maybe"},
        {"torch__normalization_mean": "bad"},
        {"torch__normalization_mean": [0.1, 0.2]},
        {"torch__normalization_std": [1.0, 0.0, 1.0]},
        {"reduction__method": "mds"},
        {"reduction__standardization_epsilon": 0.0},
        {"reduction__umap_n_neighbors": 1},
        {"reduction__umap_n_jobs": 0},
        {"reduction__umap_min_dist": 1.1},
        {"reduction__umap_min_dist": "bad"},
        {"reduction__tsne_perplexity": 0.0},
        {"outlier__contamination": 0.0},
        {"outlier__neighbors": 1},
        {"outlier__distance_std_multiplier": False},
        {"ui__max_display_paths": 0},
    ],
)
def test_invalid_embedding_settings_are_rejected(overrides) -> None:
    with pytest.raises(ValueError):
        EmbeddingVisualizerSettings.from_config(_config(**overrides))


@pytest.mark.parametrize("config", [{}, object()])
def test_missing_embedding_settings_are_rejected(config) -> None:
    with pytest.raises(ValueError, match="缺少语义嵌入配置"):
        EmbeddingVisualizerSettings.from_config(config)


def test_configuration_getter_failure_is_reported_as_missing() -> None:
    class BrokenConfig:
        @staticmethod
        def get(*_args):
            raise RuntimeError("unavailable")

    with pytest.raises(ValueError, match="缺少语义嵌入配置"):
        EmbeddingVisualizerSettings.from_config(BrokenConfig())


def test_boolean_strings_are_normalized() -> None:
    settings = EmbeddingVisualizerSettings.from_config(
        _config(
            recursive="yes",
            torch__pretrained="off",
            torch__allow_weight_download="on",
        )
    )

    assert settings.recursive is True
    assert settings.torch_pretrained is False
    assert settings.torch_allow_weight_download is True


def test_hog_extractor_keeps_only_decodable_images_and_caps_details(
    tmp_path,
) -> None:
    valid = tmp_path / "valid.jpg"
    _write_image(valid)
    corrupt_paths = [tmp_path / f"bad_{index}.jpg" for index in range(3)]
    for path in corrupt_paths:
        path.write_text("not an image", encoding="utf-8")

    result = EmbeddingFeatureExtractor(_settings()).extract(
        [str(valid), *(str(path) for path in corrupt_paths)]
    )

    assert result.backend == "hog"
    assert result.image_paths == [str(valid)]
    assert result.features.shape[0] == 1
    assert result.failed_count == 3
    assert len(result.failures) == 2
    assert result.warnings == []


def test_hog_extractor_reports_decode_and_descriptor_failures(
    tmp_path,
    monkeypatch,
) -> None:
    image_path = tmp_path / "valid.jpg"
    _write_image(image_path)
    monkeypatch.setattr(cv2, "resize", lambda *_args, **_kwargs: (_ for _ in ()).throw(cv2.error("resize")))

    result = EmbeddingFeatureExtractor(_settings()).extract([str(image_path)])

    assert result.features.shape[0] == 0
    assert result.failed_count == 1
    assert "resize" in result.failures[0]["error"]


@pytest.mark.parametrize(
    ("feature", "expected_error"),
    [
        (None, "HOG 未生成特征"),
        (np.array([[np.nan]], dtype=np.float32), "NaN"),
    ],
)
def test_hog_extractor_rejects_invalid_descriptor_output(
    tmp_path,
    monkeypatch,
    feature,
    expected_error,
) -> None:
    image_path = tmp_path / "valid.jpg"
    _write_image(image_path)

    class FakeDescriptor:
        @staticmethod
        def compute(_image):
            return feature

        @staticmethod
        def getDescriptorSize():
            return 1

    monkeypatch.setattr(cv2, "HOGDescriptor", lambda *_args: FakeDescriptor())
    result = EmbeddingFeatureExtractor(_settings()).extract([str(image_path)])

    assert result.failed_count == 1
    assert expected_error in result.failures[0]["error"]


def test_hog_extractor_honors_cancellation(tmp_path) -> None:
    image_path = tmp_path / "valid.jpg"
    _write_image(image_path)

    with pytest.raises(EmbeddingAnalysisCancelled):
        EmbeddingFeatureExtractor(_settings()).extract(
            [str(image_path)],
            should_cancel=lambda: True,
        )


def test_auto_backend_falls_back_to_hog(tmp_path, monkeypatch) -> None:
    image_path = tmp_path / "valid.jpg"
    _write_image(image_path)
    extractor = EmbeddingFeatureExtractor(_settings(backend="auto"))

    def unavailable(*_args, **_kwargs):
        raise EmbeddingBackendUnavailable("no cached weights")

    monkeypatch.setattr(extractor, "_extract_torch", unavailable)
    result = extractor.extract([str(image_path)])

    assert result.backend == "hog"
    assert result.failed_count == 0
    assert "no cached weights" in result.warnings[0]


def test_torch_backend_reports_missing_runtime(monkeypatch) -> None:
    original_import = builtins.__import__

    def fail_torch(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("missing")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_torch)
    extractor = EmbeddingFeatureExtractor(_settings(backend="torch"))

    with pytest.raises(EmbeddingBackendUnavailable, match="缺少可用"):
        extractor.extract(["image.jpg"])


def test_torch_backend_refuses_uncached_pretrained_weights(
    tmp_path,
    monkeypatch,
) -> None:
    import torch

    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path / "torch"))
    extractor = EmbeddingFeatureExtractor(
        _settings(backend="torch", torch__pretrained=True)
    )

    with pytest.raises(EmbeddingBackendUnavailable, match="禁止自动下载"):
        extractor.extract(["image.jpg"])


def test_torch_backend_rejects_unavailable_cuda(monkeypatch) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    extractor = EmbeddingFeatureExtractor(
        _settings(backend="torch", torch__device="cuda:0")
    )

    with pytest.raises(EmbeddingBackendUnavailable, match="CUDA"):
        extractor.extract(["image.jpg"])


def test_torch_backend_reports_model_initialization_failure(
    monkeypatch,
) -> None:
    import torchvision.models

    def fail_model(**_kwargs):
        raise RuntimeError("broken model")

    monkeypatch.setattr(torchvision.models, "resnet18", fail_model)
    extractor = EmbeddingFeatureExtractor(_settings(backend="torch"))

    with pytest.raises(EmbeddingBackendUnavailable, match="初始化失败"):
        extractor.extract(["image.jpg"])


def _patch_fake_resnet(monkeypatch, output):
    import torchvision.models

    class FakeModel:
        fc = None

        def eval(self):
            return self

        def to(self, _device):
            return self

        def __call__(self, batch):
            if isinstance(output, Exception):
                raise output
            return output(batch) if callable(output) else output

    monkeypatch.setattr(
        torchvision.models,
        "resnet18",
        lambda **_kwargs: FakeModel(),
    )


def test_torch_backend_all_invalid_images_returns_empty_matrix(
    tmp_path,
    monkeypatch,
) -> None:
    corrupt_paths = [tmp_path / f"bad_{index}.jpg" for index in range(3)]
    for path in corrupt_paths:
        path.write_text("bad", encoding="utf-8")
    _patch_fake_resnet(monkeypatch, lambda batch: batch)
    extractor = EmbeddingFeatureExtractor(_settings(backend="torch"))

    result = extractor.extract([str(path) for path in corrupt_paths])

    assert result.features.shape == (0, 0)
    assert result.failed_count == 3
    assert len(result.failures) == 2


def test_torch_backend_handles_empty_input(monkeypatch) -> None:
    import torch

    _patch_fake_resnet(
        monkeypatch,
        lambda batch: torch.zeros((len(batch), 4)),
    )
    result = EmbeddingFeatureExtractor(
        _settings(backend="torch")
    ).extract([])

    assert result.features.shape == (0, 0)
    assert result.failed_count == 0


def test_torch_backend_allows_explicit_weight_download_policy(
    tmp_path,
    monkeypatch,
) -> None:
    import torch

    image_path = tmp_path / "valid.jpg"
    _write_image(image_path)
    _patch_fake_resnet(
        monkeypatch,
        lambda batch: torch.zeros((len(batch), 4)),
    )
    extractor = EmbeddingFeatureExtractor(
        _settings(
            backend="torch",
            torch__pretrained=True,
            torch__allow_weight_download=True,
        )
    )

    result = extractor.extract([str(image_path)])

    assert result.features.shape == (1, 4)


@pytest.mark.parametrize(
    ("output", "expected_error"),
    [
        (RuntimeError("inference failed"), "推理失败"),
        (lambda _batch: __import__("torch").zeros((0, 4)), "输出形状"),
        (
            lambda batch: __import__("torch").full(
                (len(batch), 4),
                float("nan"),
            ),
            "NaN",
        ),
    ],
)
def test_torch_backend_rejects_invalid_inference_outputs(
    tmp_path,
    monkeypatch,
    output,
    expected_error,
) -> None:
    image_path = tmp_path / "valid.jpg"
    _write_image(image_path)
    _patch_fake_resnet(monkeypatch, output)
    extractor = EmbeddingFeatureExtractor(_settings(backend="torch"))

    with pytest.raises(EmbeddingBackendUnavailable, match=expected_error):
        extractor.extract([str(image_path)])


def test_torch_backend_runs_on_cpu_and_skips_bad_images(tmp_path) -> None:
    valid = tmp_path / "valid.jpg"
    corrupt = tmp_path / "bad.jpg"
    _write_image(valid)
    corrupt.write_text("bad", encoding="utf-8")
    extractor = EmbeddingFeatureExtractor(
        _settings(backend="torch", torch__device="cpu")
    )

    result = extractor.extract([str(valid), str(corrupt)])

    assert result.backend == "torch"
    assert result.image_paths == [str(valid)]
    assert result.features.shape == (1, 512)
    assert result.failed_count == 1
    assert np.isfinite(result.features).all()


@pytest.mark.parametrize(
    "features",
    [
        np.zeros((1, 2, 3), dtype=np.float32),
        np.array([[np.nan]], dtype=np.float32),
    ],
)
def test_reduction_rejects_invalid_feature_matrices(features) -> None:
    with pytest.raises(ValueError):
        reduce_embeddings(features, method="pca", settings=_settings())


def test_reduction_handles_empty_single_row_and_pca() -> None:
    settings = _settings()

    empty = reduce_embeddings(
        np.zeros((0, 3), dtype=np.float32),
        method="pca",
        settings=settings,
    )
    single = reduce_embeddings(
        np.ones(3, dtype=np.float32),
        method="pca",
        settings=settings,
    )
    pca = reduce_embeddings(
        np.arange(15, dtype=np.float32).reshape(5, 3),
        method="pca",
        settings=settings,
    )

    assert empty.embeddings.shape == (0, 2)
    assert empty.method == "none"
    assert single.embeddings.shape == (1, 2)
    assert pca.embeddings.shape == (5, 2)
    assert pca.method == "pca"
    assert reduce_to_2d(
        np.ones((2, 1), dtype=np.float32),
        method="pca",
        cfg=BASE_CONFIG,
    ).shape == (2, 2)


def test_reduction_rejects_unknown_method_and_honors_cancellation() -> None:
    features = np.ones((3, 2), dtype=np.float32)

    with pytest.raises(ValueError, match="method"):
        reduce_embeddings(features, method="mds", settings=_settings())
    with pytest.raises(EmbeddingAnalysisCancelled):
        reduce_embeddings(
            features,
            method="pca",
            settings=_settings(),
            should_cancel=lambda: True,
        )
    with pytest.raises(ValueError, match="method"):
        reduce_to_2d(features, method="", cfg=BASE_CONFIG)


def test_umap_and_tsne_keep_every_input_row(monkeypatch) -> None:
    features = np.arange(30, dtype=np.float32).reshape(10, 3)
    captured = {}
    umap_module = ModuleType("umap")

    class FakeUmap:
        def __init__(self, **kwargs):
            captured["umap_kwargs"] = kwargs

        def fit_transform(self, matrix):
            captured["umap_rows"] = len(matrix)
            return np.zeros((len(matrix), 2), dtype=np.float32)

    umap_module.UMAP = FakeUmap
    monkeypatch.setitem(sys.modules, "umap", umap_module)
    umap_result = reduce_embeddings(
        features,
        method="umap",
        settings=_settings(),
    )

    import sklearn.manifold

    class FakeTsne:
        def __init__(self, **kwargs):
            captured["tsne_kwargs"] = kwargs

        def fit_transform(self, matrix):
            captured["tsne_rows"] = len(matrix)
            return np.ones((len(matrix), 2), dtype=np.float32)

    monkeypatch.setattr(sklearn.manifold, "TSNE", FakeTsne)
    tsne_result = reduce_embeddings(
        features,
        method="tsne",
        settings=_settings(),
    )

    assert umap_result.embeddings.shape == (10, 2)
    assert captured["umap_rows"] == 10
    assert tsne_result.embeddings.shape == (10, 2)
    assert captured["tsne_rows"] == 10


def test_reduction_falls_back_from_umap_and_tsne_to_pca(
    monkeypatch,
) -> None:
    umap_module = ModuleType("umap")

    class BrokenUmap:
        def __init__(self, **_kwargs):
            raise RuntimeError("umap failed")

    umap_module.UMAP = BrokenUmap
    monkeypatch.setitem(sys.modules, "umap", umap_module)
    import sklearn.manifold

    class BrokenTsne:
        def __init__(self, **_kwargs):
            raise RuntimeError("tsne failed")

    monkeypatch.setattr(sklearn.manifold, "TSNE", BrokenTsne)
    result = reduce_embeddings(
        np.arange(12, dtype=np.float32).reshape(4, 3),
        method="umap",
        settings=_settings(),
    )

    assert result.method == "pca"
    assert len(result.warnings) == 2
    assert result.embeddings.shape == (4, 2)


@pytest.mark.parametrize("method", ["umap", "tsne"])
def test_reduction_does_not_swallow_post_fit_cancellation(
    method,
    monkeypatch,
) -> None:
    if method == "umap":
        module = ModuleType("umap")

        class Reducer:
            def __init__(self, **_kwargs):
                pass

            @staticmethod
            def fit_transform(matrix):
                return np.zeros((len(matrix), 2), dtype=np.float32)

        module.UMAP = Reducer
        monkeypatch.setitem(sys.modules, "umap", module)
    else:
        import sklearn.manifold

        class Reducer:
            def __init__(self, **_kwargs):
                pass

            @staticmethod
            def fit_transform(matrix):
                return np.zeros((len(matrix), 2), dtype=np.float32)

        monkeypatch.setattr(sklearn.manifold, "TSNE", Reducer)

    calls = iter((False, True))
    with pytest.raises(EmbeddingAnalysisCancelled):
        reduce_embeddings(
            np.ones((4, 3), dtype=np.float32),
            method=method,
            settings=_settings(),
            should_cancel=lambda: next(calls),
        )


def test_invalid_umap_output_falls_back_to_tsne(monkeypatch) -> None:
    module = ModuleType("umap")

    class BadUmap:
        def __init__(self, **_kwargs):
            pass

        @staticmethod
        def fit_transform(_matrix):
            return np.zeros((1, 3), dtype=np.float32)

    module.UMAP = BadUmap
    monkeypatch.setitem(sys.modules, "umap", module)
    import sklearn.manifold

    class GoodTsne:
        def __init__(self, **_kwargs):
            pass

        @staticmethod
        def fit_transform(matrix):
            return np.zeros((len(matrix), 2), dtype=np.float32)

    monkeypatch.setattr(sklearn.manifold, "TSNE", GoodTsne)
    result = reduce_embeddings(
        np.ones((4, 3), dtype=np.float32),
        method="umap",
        settings=_settings(),
    )

    assert result.method == "tsne"
    assert "无效的降维形状" in result.warnings[0]


def test_nonfinite_tsne_output_falls_back_to_pca(monkeypatch) -> None:
    import sklearn.manifold

    class NonfiniteTsne:
        def __init__(self, **_kwargs):
            pass

        @staticmethod
        def fit_transform(matrix):
            return np.full((len(matrix), 2), np.nan, dtype=np.float32)

    monkeypatch.setattr(sklearn.manifold, "TSNE", NonfiniteTsne)
    result = reduce_embeddings(
        np.ones((4, 3), dtype=np.float32),
        method="tsne",
        settings=_settings(),
    )

    assert result.method == "pca"
    assert "NaN 或 Inf" in result.warnings[0]


@pytest.mark.parametrize(
    "embeddings",
    [
        np.zeros(3, dtype=np.float32),
        np.zeros((3, 1), dtype=np.float32),
        np.array([[np.nan, 0.0]], dtype=np.float32),
    ],
)
def test_outlier_analysis_rejects_invalid_embeddings(embeddings) -> None:
    with pytest.raises(ValueError):
        analyze_outliers(embeddings, settings=_settings())


def test_outlier_analysis_handles_small_and_lof_inputs() -> None:
    small = analyze_outliers(
        np.zeros((2, 2), dtype=np.float32),
        settings=_settings(),
    )
    regular = analyze_outliers(
        np.array(
            [[0, 0], [0.1, 0], [0, 0.1], [0.1, 0.1], [10, 10]],
            dtype=np.float32,
        ),
        settings=_settings(),
    )

    assert small.method == "none"
    assert small.mask.tolist() == [False, False]
    assert regular.method == "lof"
    assert regular.mask.shape == (5,)


def test_outlier_analysis_falls_back_to_distance(monkeypatch) -> None:
    import sklearn.neighbors

    class BrokenLof:
        def __init__(self, **_kwargs):
            raise RuntimeError("lof failed")

    monkeypatch.setattr(sklearn.neighbors, "LocalOutlierFactor", BrokenLof)
    result = analyze_outliers(
        np.array([[0, 0], [0, 0], [10, 10]], dtype=np.float32),
        settings=_settings(outlier__distance_std_multiplier=0.5),
    )

    assert result.method == "distance"
    assert result.mask.tolist() == [False, False, True]
    assert "lof failed" in result.warnings[0]


def test_outlier_analysis_rejects_misaligned_lof_output(monkeypatch) -> None:
    import sklearn.neighbors

    class MisalignedLof:
        def __init__(self, **_kwargs):
            pass

        @staticmethod
        def fit_predict(_embeddings):
            return np.array([-1])

    monkeypatch.setattr(
        sklearn.neighbors,
        "LocalOutlierFactor",
        MisalignedLof,
    )
    result = analyze_outliers(
        np.zeros((3, 2), dtype=np.float32),
        settings=_settings(),
    )

    assert result.method == "distance"
    assert "无效的结果数量" in result.warnings[0]


@pytest.mark.parametrize("contamination", [True, "bad", 0.0, 0.6, np.nan])
def test_legacy_outlier_helper_rejects_bad_contamination(contamination) -> None:
    with pytest.raises(ValueError, match="contamination"):
        detect_outliers(
            np.zeros((3, 2), dtype=np.float32),
            contamination=contamination,
            cfg=BASE_CONFIG,
        )


def test_legacy_outlier_helper_accepts_override() -> None:
    mask = detect_outliers(
        np.array([[0, 0], [0, 0], [10, 10]], dtype=np.float32),
        contamination=0.3,
        cfg=BASE_CONFIG,
    )

    assert mask.shape == (3,)
    assert detect_outliers(
        np.zeros((2, 2), dtype=np.float32),
        cfg=BASE_CONFIG,
    ).shape == (2,)


def test_visualizer_runs_recursively_and_preserves_alignment(tmp_path) -> None:
    _write_image(tmp_path / "root.jpg", 10)
    _write_image(tmp_path / "nested" / "next.png", 200)
    (tmp_path / "nested" / "bad.jpg").write_text("bad", encoding="utf-8")

    result = EmbeddingVisualizer(tmp_path, BASE_CONFIG).run(method="pca")

    assert result["scanned_images"] == 3
    assert result["processed_images"] == 2
    assert result["failed_images"] == 1
    assert len(result["image_paths"]) == 2
    assert len(result["embeddings_2d"]) == 2
    assert len(result["outlier_mask"]) == 2
    assert result["feature_backend"] == "hog"
    assert result["reduction_method"] == "pca"
    assert result["ui_max_display_paths"] == 2


def test_visualizer_reports_empty_and_all_invalid_directories(tmp_path) -> None:
    empty = EmbeddingVisualizer(tmp_path, BASE_CONFIG).run()
    assert empty["warnings"]
    assert empty["processed_images"] == 0

    (tmp_path / "bad.jpg").write_text("bad", encoding="utf-8")
    invalid = EmbeddingVisualizer(tmp_path, BASE_CONFIG).run()
    assert invalid["scanned_images"] == 1
    assert invalid["failed_images"] == 1
    assert invalid["image_paths"] == []


def test_visualizer_rejects_bad_paths_and_resource_overflow(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        EmbeddingVisualizer(tmp_path / "missing", BASE_CONFIG).run()
    file_path = tmp_path / "file.jpg"
    _write_image(file_path)
    with pytest.raises(NotADirectoryError):
        EmbeddingVisualizer(file_path, BASE_CONFIG).run()

    _write_image(tmp_path / "second.jpg")
    with pytest.raises(ValueError, match="超过配置上限"):
        EmbeddingVisualizer(tmp_path, _config(max_images=1)).run()
    with pytest.raises(ValueError, match="images_dir"):
        EmbeddingVisualizer(" ", BASE_CONFIG)


def test_visualizer_honors_initial_cancellation(tmp_path) -> None:
    _write_image(tmp_path / "image.jpg")

    with pytest.raises(EmbeddingAnalysisCancelled):
        EmbeddingVisualizer(tmp_path, BASE_CONFIG).run(
            should_cancel=lambda: True,
        )


def test_visualizer_translates_scan_cancellation(tmp_path) -> None:
    _write_image(tmp_path / "image.jpg")
    calls = iter((False, True, True))

    with pytest.raises(EmbeddingAnalysisCancelled):
        EmbeddingVisualizer(tmp_path, BASE_CONFIG).run(
            should_cancel=lambda: next(calls),
        )


def test_visualizer_preserves_unrelated_scan_failures(
    tmp_path,
    monkeypatch,
) -> None:
    _write_image(tmp_path / "image.jpg")
    monkeypatch.setattr(
        "yolov8.data.embedding_visualizer.iter_image_files",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("scan failed")
        ),
    )

    with pytest.raises(RuntimeError, match="scan failed"):
        EmbeddingVisualizer(tmp_path, BASE_CONFIG).run(
            should_cancel=lambda: False,
        )


def test_visualizer_detects_reduction_and_outlier_alignment_bugs(
    tmp_path,
    monkeypatch,
) -> None:
    _write_image(tmp_path / "image.jpg")
    visualizer = EmbeddingVisualizer(tmp_path, BASE_CONFIG)

    monkeypatch.setattr(
        "yolov8.data.embedding_visualizer.reduce_embeddings",
        lambda *_args, **_kwargs: ReductionResult(
            np.zeros((0, 2), dtype=np.float32),
            "pca",
            [],
        ),
    )
    with pytest.raises(RuntimeError, match="降维结果数量"):
        visualizer.run()

    monkeypatch.setattr(
        "yolov8.data.embedding_visualizer.reduce_embeddings",
        lambda *_args, **_kwargs: ReductionResult(
            np.zeros((1, 2), dtype=np.float32),
            "pca",
            [],
        ),
    )
    monkeypatch.setattr(
        "yolov8.data.embedding_visualizer.analyze_outliers",
        lambda *_args, **_kwargs: OutlierResult(
            np.zeros(0, dtype=bool),
            "none",
            [],
        ),
    )
    with pytest.raises(RuntimeError, match="离群点结果数量"):
        visualizer.run()
