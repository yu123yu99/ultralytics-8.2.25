"""Feature extraction backends used by dataset embedding visualization."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import cv2
import numpy as np

from yolov8.data.embedding_visualizer_config import EmbeddingVisualizerSettings


CancelCallback = Callable[[], bool] | None


class EmbeddingAnalysisCancelled(RuntimeError):
    """Raised when a caller cancels embedding analysis."""


class EmbeddingBackendUnavailable(RuntimeError):
    """Raised when a requested feature backend cannot be initialized."""


@dataclass(frozen=True)
class EmbeddingExtractionResult:
    image_paths: list[str]
    features: np.ndarray
    backend: str
    failed_count: int
    failures: list[dict[str, str]]
    warnings: list[str]


def ensure_not_cancelled(should_cancel: CancelCallback) -> None:
    if should_cancel is not None and should_cancel():
        raise EmbeddingAnalysisCancelled("语义嵌入分析已取消")


class EmbeddingFeatureExtractor:
    """Extract aligned feature rows while preserving successful source paths."""

    def __init__(
        self,
        settings: EmbeddingVisualizerSettings,
        logger: logging.Logger | None = None,
    ):
        self.settings = settings
        self.logger = logger or logging.getLogger(self.__class__.__name__)

    def extract(
        self,
        image_paths: list[str],
        should_cancel: CancelCallback = None,
    ) -> EmbeddingExtractionResult:
        backend = self.settings.backend
        if backend == "hog":
            return self._extract_hog(image_paths, should_cancel)
        if backend == "torch":
            return self._extract_torch(image_paths, should_cancel)
        try:
            return self._extract_torch(image_paths, should_cancel)
        except EmbeddingBackendUnavailable as exc:
            self.logger.info("Torch 特征后端不可用，回退到 HOG: %s", exc)
            result = self._extract_hog(image_paths, should_cancel)
            return EmbeddingExtractionResult(
                image_paths=result.image_paths,
                features=result.features,
                backend=result.backend,
                failed_count=result.failed_count,
                failures=result.failures,
                warnings=[f"Torch 特征后端不可用，已回退到 HOG: {exc}"],
            )

    def _extract_hog(
        self,
        image_paths: list[str],
        should_cancel: CancelCallback,
    ) -> EmbeddingExtractionResult:
        settings = self.settings
        window = (settings.hog_image_size, settings.hog_image_size)
        block = (settings.hog_block_size, settings.hog_block_size)
        stride = (settings.hog_block_stride, settings.hog_block_stride)
        cell = (settings.hog_cell_size, settings.hog_cell_size)
        descriptor = cv2.HOGDescriptor(
            window,
            block,
            stride,
            cell,
            settings.hog_bins,
        )
        features: list[np.ndarray] = []
        successful_paths: list[str] = []
        failures: list[dict[str, str]] = []
        failed_count = 0
        for image_path in image_paths:
            ensure_not_cancelled(should_cancel)
            try:
                encoded = np.fromfile(image_path, dtype=np.uint8)
                image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("文件不是可解码图像")
                resized = cv2.resize(image, window)
                grayscale = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
                feature = descriptor.compute(grayscale)
                if feature is None:
                    raise ValueError("HOG 未生成特征")
                flattened = feature.reshape(-1).astype(np.float32)
                if not np.isfinite(flattened).all():
                    raise ValueError("HOG 特征包含 NaN 或 Inf")
                features.append(flattened)
                successful_paths.append(image_path)
            except (OSError, ValueError, cv2.error) as exc:
                failed_count += 1
                if len(failures) < settings.max_error_records:
                    failures.append({"path": image_path, "error": str(exc)})
        feature_matrix = (
            np.stack(features).astype(np.float32)
            if features
            else np.zeros((0, descriptor.getDescriptorSize()), dtype=np.float32)
        )
        return EmbeddingExtractionResult(
            image_paths=successful_paths,
            features=feature_matrix,
            backend="hog",
            failed_count=failed_count,
            failures=failures,
            warnings=[],
        )

    def _extract_torch(
        self,
        image_paths: list[str],
        should_cancel: CancelCallback,
    ) -> EmbeddingExtractionResult:
        try:
            import torch
            import torchvision.transforms as transforms
            from PIL import Image
            from torchvision.models import ResNet18_Weights, resnet18
        except Exception as exc:
            raise EmbeddingBackendUnavailable(
                f"缺少可用的 torch/torchvision/Pillow: {exc}"
            ) from exc

        settings = self.settings
        device_name = settings.torch_device
        if device_name.lower() == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        if device_name.lower().startswith("cuda") and not torch.cuda.is_available():
            raise EmbeddingBackendUnavailable("配置要求 CUDA，但当前环境不可用")

        weights = None
        if settings.torch_pretrained:
            weights = ResNet18_Weights.DEFAULT
            checkpoint_name = Path(urlparse(weights.url).path).name
            checkpoint_path = (
                Path(torch.hub.get_dir()) / "checkpoints" / checkpoint_name
            )
            if (
                not settings.torch_allow_weight_download
                and not checkpoint_path.is_file()
            ):
                raise EmbeddingBackendUnavailable(
                    f"预训练权重未缓存且禁止自动下载: {checkpoint_path}"
                )

        try:
            model = resnet18(weights=weights)
            model.fc = torch.nn.Identity()
            model.eval().to(device_name)
        except Exception as exc:
            raise EmbeddingBackendUnavailable(f"ResNet18 初始化失败: {exc}") from exc

        transform = transforms.Compose(
            [
                transforms.Resize(
                    (settings.torch_input_size, settings.torch_input_size)
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=settings.normalization_mean,
                    std=settings.normalization_std,
                ),
            ]
        )
        successful_paths: list[str] = []
        feature_batches: list[np.ndarray] = []
        failures: list[dict[str, str]] = []
        failed_count = 0
        with torch.no_grad():
            # Both empty and non-empty inputs are tested; coverage.py 5.x cannot
            # observe the zero-iteration arc inside torch.no_grad().
            for start in range(  # pragma: no branch
                0,
                len(image_paths),
                settings.torch_batch_size,
            ):
                ensure_not_cancelled(should_cancel)
                tensors = []
                batch_paths = []
                for image_path in image_paths[
                    start : start + settings.torch_batch_size
                ]:
                    ensure_not_cancelled(should_cancel)
                    try:
                        encoded = np.fromfile(image_path, dtype=np.uint8)
                        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                        if decoded is None:
                            raise ValueError("文件不是可解码图像")
                        rgb_image = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
                        tensors.append(transform(Image.fromarray(rgb_image)))
                        batch_paths.append(image_path)
                    except (OSError, ValueError, cv2.error) as exc:
                        failed_count += 1
                        if len(failures) < settings.max_error_records:
                            failures.append(
                                {"path": image_path, "error": str(exc)}
                            )
                if not tensors:
                    continue
                try:
                    batch = torch.stack(tensors).to(device_name)
                    output = model(batch).detach().cpu().numpy().astype(np.float32)
                except Exception as exc:
                    raise EmbeddingBackendUnavailable(
                        f"Torch 特征推理失败: {exc}"
                    ) from exc
                if output.ndim != 2 or output.shape[0] != len(batch_paths):
                    raise EmbeddingBackendUnavailable("Torch 特征输出形状无效")
                if not np.isfinite(output).all():
                    raise EmbeddingBackendUnavailable(
                        "Torch 特征包含 NaN 或 Inf"
                    )
                feature_batches.append(output)
                successful_paths.extend(batch_paths)
        features = (
            np.concatenate(feature_batches, axis=0)
            if feature_batches
            else np.zeros((0, 0), dtype=np.float32)
        )
        return EmbeddingExtractionResult(
            image_paths=successful_paths,
            features=features,
            backend="torch",
            failed_count=failed_count,
            failures=failures,
            warnings=[],
        )


__all__ = [
    "EmbeddingAnalysisCancelled",
    "EmbeddingBackendUnavailable",
    "EmbeddingExtractionResult",
    "EmbeddingFeatureExtractor",
    "ensure_not_cancelled",
]
