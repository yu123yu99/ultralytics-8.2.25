"""Dataset embedding reduction and outlier analysis."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from yolov8.data.embedding_features import (
    CancelCallback,
    EmbeddingAnalysisCancelled,
    EmbeddingFeatureExtractor,
    ensure_not_cancelled,
)
from yolov8.data.embedding_visualizer_config import EmbeddingVisualizerSettings
from yolov8.utils.data.image_extensions import iter_image_files


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReductionResult:
    embeddings: np.ndarray
    method: str
    warnings: list[str]


@dataclass(frozen=True)
class OutlierResult:
    mask: np.ndarray
    method: str
    warnings: list[str]


def _validate_feature_matrix(features: np.ndarray) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2:
        raise ValueError("features 必须是二维矩阵")
    if not np.isfinite(matrix).all():
        raise ValueError("features 不能包含 NaN 或 Inf")
    return matrix


def _pca(features: np.ndarray) -> np.ndarray:
    centered = features - features.mean(axis=0, keepdims=True)
    _, _, right_vectors = np.linalg.svd(centered, full_matrices=False)
    projection = centered @ right_vectors[:2].T
    if projection.shape[1] < 2:
        projection = np.pad(
            projection,
            ((0, 0), (0, 2 - projection.shape[1])),
            mode="constant",
        )
    return projection[:, :2].astype(np.float32)


def _validated_embeddings(
    value: Any,
    row_count: int,
    method: str,
) -> np.ndarray:
    embeddings = np.asarray(value, dtype=np.float32)
    if embeddings.shape != (row_count, 2):
        raise ValueError(f"{method} 返回了无效的降维形状: {embeddings.shape}")
    if not np.isfinite(embeddings).all():
        raise ValueError(f"{method} 返回了 NaN 或 Inf")
    return embeddings


def reduce_embeddings(
    features: np.ndarray,
    *,
    method: str,
    settings: EmbeddingVisualizerSettings,
    should_cancel: CancelCallback = None,
) -> ReductionResult:
    """Reduce a feature matrix without changing its row count."""
    matrix = _validate_feature_matrix(features)
    requested = str(method).strip().lower()
    if requested not in settings.SUPPORTED_REDUCTION_METHODS:
        raise ValueError("method 必须是 umap、tsne 或 pca")
    row_count = matrix.shape[0]
    if row_count == 0 or matrix.shape[1] == 0:
        return ReductionResult(
            np.zeros((row_count, 2), dtype=np.float32),
            "none",
            [],
        )
    if row_count == 1:
        return ReductionResult(np.zeros((1, 2), dtype=np.float32), "none", [])

    standard_deviation = matrix.std(axis=0, keepdims=True)
    normalized = (matrix - matrix.mean(axis=0, keepdims=True)) / (
        standard_deviation + settings.standardization_epsilon
    )
    warnings: list[str] = []
    ensure_not_cancelled(should_cancel)

    if requested == "umap":
        try:
            import umap

            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=min(settings.umap_n_neighbors, row_count - 1),
                min_dist=settings.umap_min_dist,
                random_state=settings.random_seed,
                n_jobs=settings.umap_n_jobs,
                verbose=False,
            )
            embeddings = _validated_embeddings(
                reducer.fit_transform(normalized),
                row_count,
                "UMAP",
            )
            ensure_not_cancelled(should_cancel)
            return ReductionResult(embeddings, "umap", warnings)
        except EmbeddingAnalysisCancelled:
            raise
        except Exception as exc:
            warnings.append(f"UMAP 失败，已回退到 t-SNE: {exc}")
            requested = "tsne"

    if requested == "tsne":
        try:
            from sklearn.manifold import TSNE

            perplexity = min(settings.tsne_perplexity, row_count - 1)
            reducer = TSNE(
                n_components=2,
                perplexity=perplexity,
                random_state=settings.random_seed,
            )
            embeddings = _validated_embeddings(
                reducer.fit_transform(normalized),
                row_count,
                "t-SNE",
            )
            ensure_not_cancelled(should_cancel)
            return ReductionResult(embeddings, "tsne", warnings)
        except EmbeddingAnalysisCancelled:
            raise
        except Exception as exc:
            warnings.append(f"t-SNE 失败，已回退到 PCA: {exc}")

    ensure_not_cancelled(should_cancel)
    return ReductionResult(_pca(normalized), "pca", warnings)


def reduce_to_2d(
    features: np.ndarray,
    method: str | None = None,
    cfg: Any = None,
) -> np.ndarray:
    """Backward-compatible reduction helper."""
    settings = EmbeddingVisualizerSettings.from_config(cfg)
    return reduce_embeddings(
        features,
        method=settings.reduction_method if method is None else method,
        settings=settings,
    ).embeddings


def analyze_outliers(
    embeddings_2d: np.ndarray,
    *,
    settings: EmbeddingVisualizerSettings,
) -> OutlierResult:
    """Detect outliers with LOF and a deterministic distance fallback."""
    embeddings = np.asarray(embeddings_2d, dtype=np.float32)
    if embeddings.ndim != 2 or embeddings.shape[1] != 2:
        raise ValueError("embeddings_2d 必须是形状为 (N, 2) 的矩阵")
    if not np.isfinite(embeddings).all():
        raise ValueError("embeddings_2d 不能包含 NaN 或 Inf")
    row_count = embeddings.shape[0]
    if row_count < 3:
        return OutlierResult(np.zeros(row_count, dtype=bool), "none", [])
    try:
        from sklearn.neighbors import LocalOutlierFactor

        detector = LocalOutlierFactor(
            n_neighbors=min(settings.outlier_neighbors, row_count - 1),
            contamination=settings.outlier_contamination,
        )
        predictions = np.asarray(detector.fit_predict(embeddings))
        if predictions.shape != (row_count,):
            raise ValueError("LOF 返回了无效的结果数量")
        return OutlierResult(predictions == -1, "lof", [])
    except Exception as exc:
        center = embeddings.mean(axis=0)
        distances = np.linalg.norm(embeddings - center, axis=1)
        threshold = (
            distances.mean()
            + settings.distance_std_multiplier * distances.std()
        )
        return OutlierResult(
            distances > threshold,
            "distance",
            [f"LOF 失败，已回退到距离法: {exc}"],
        )


def detect_outliers(
    embeddings_2d: np.ndarray,
    contamination: float | None = None,
    cfg: Any = None,
) -> np.ndarray:
    """Backward-compatible outlier helper with strict contamination checks."""
    settings = EmbeddingVisualizerSettings.from_config(cfg)
    if contamination is not None:
        if isinstance(contamination, bool):
            raise ValueError("contamination 必须位于 (0, 0.5]")
        try:
            value = float(contamination)
        except (TypeError, ValueError) as exc:
            raise ValueError("contamination 必须位于 (0, 0.5]") from exc
        if not np.isfinite(value) or not 0.0 < value <= 0.5:
            raise ValueError("contamination 必须位于 (0, 0.5]")
        settings = replace(settings, outlier_contamination=value)
    return analyze_outliers(embeddings_2d, settings=settings).mask


class EmbeddingVisualizer:
    """Orchestrate image discovery, feature extraction, reduction, and QA."""

    def __init__(self, images_dir: str | Path, cfg: Any = None):
        directory_value = str(images_dir).strip()
        if not directory_value:
            raise ValueError("images_dir must not be empty")
        self.images_dir = Path(directory_value).expanduser()
        self.cfg = cfg
        self.settings = EmbeddingVisualizerSettings.from_config(cfg)
        self.logger = logging.getLogger(self.__class__.__name__)

    def _empty_result(
        self,
        *,
        scanned_images: int,
        failed_images: int = 0,
        failures: list[dict[str, str]] | None = None,
        warnings: list[str] | None = None,
    ) -> dict[str, Any]:
        return {
            "image_paths": [],
            "embeddings_2d": [],
            "outlier_mask": [],
            "scanned_images": scanned_images,
            "processed_images": 0,
            "failed_images": failed_images,
            "failures": failures or [],
            "warnings": warnings or [],
            "feature_backend": "none",
            "reduction_method": "none",
            "outlier_method": "none",
            "ui_max_display_paths": self.settings.ui_max_display_paths,
        }

    def run(
        self,
        method: str | None = None,
        *,
        should_cancel: CancelCallback = None,
    ) -> dict[str, Any]:
        """Execute the complete embedding visualization workflow."""
        if not self.images_dir.exists():
            raise FileNotFoundError(f"图像目录不存在: {self.images_dir}")
        if not self.images_dir.is_dir():
            raise NotADirectoryError(f"图像路径不是目录: {self.images_dir}")
        ensure_not_cancelled(should_cancel)
        try:
            image_files = iter_image_files(
                self.images_dir,
                recursive=self.settings.recursive,
                config=self.cfg,
                should_cancel=should_cancel,
            )
        except RuntimeError as exc:
            if should_cancel is not None and should_cancel():
                raise EmbeddingAnalysisCancelled("语义嵌入分析已取消") from exc
            raise
        if len(image_files) > self.settings.max_images:
            raise ValueError(
                f"图像数量 {len(image_files)} 超过配置上限 "
                f"{self.settings.max_images}"
            )
        if not image_files:
            return self._empty_result(
                scanned_images=0,
                warnings=[f"图像目录中没有支持的图片: {self.images_dir}"],
            )

        extractor = EmbeddingFeatureExtractor(self.settings, self.logger)
        extraction = extractor.extract(
            [str(path) for path in image_files],
            should_cancel,
        )
        if not extraction.image_paths:
            return self._empty_result(
                scanned_images=len(image_files),
                failed_images=extraction.failed_count,
                failures=extraction.failures,
                warnings=extraction.warnings,
            )
        ensure_not_cancelled(should_cancel)
        requested_method = (
            self.settings.reduction_method if method is None else method
        )
        reduction = reduce_embeddings(
            extraction.features,
            method=requested_method,
            settings=self.settings,
            should_cancel=should_cancel,
        )
        if reduction.embeddings.shape[0] != len(extraction.image_paths):
            raise RuntimeError("降维结果数量与有效图片数量不一致")
        outliers = analyze_outliers(
            reduction.embeddings,
            settings=self.settings,
        )
        if outliers.mask.shape[0] != len(extraction.image_paths):
            raise RuntimeError("离群点结果数量与有效图片数量不一致")

        return {
            "image_paths": extraction.image_paths,
            "embeddings_2d": reduction.embeddings.tolist(),
            "outlier_mask": outliers.mask.tolist(),
            "scanned_images": len(image_files),
            "processed_images": len(extraction.image_paths),
            "failed_images": extraction.failed_count,
            "failures": extraction.failures,
            "warnings": [
                *extraction.warnings,
                *reduction.warnings,
                *outliers.warnings,
            ],
            "feature_backend": extraction.backend,
            "reduction_method": reduction.method,
            "outlier_method": outliers.method,
            "ui_max_display_paths": self.settings.ui_max_display_paths,
        }


__all__ = [
    "EmbeddingVisualizer",
    "OutlierResult",
    "ReductionResult",
    "analyze_outliers",
    "detect_outliers",
    "reduce_embeddings",
    "reduce_to_2d",
]
