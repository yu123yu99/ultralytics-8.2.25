"""Evidence-based image distribution drift monitoring backend."""

from __future__ import annotations

import logging
import math
import random
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from yolov8.data.drift_config import DriftSettings
from yolov8.data.drift_evidence import DistributionEvidence, DriftComparison
from yolov8.data.drift_metrics import (
    CalibrationResult,
    calculate_metrics,
    calibrate_thresholds,
    jensen_shannon_distance,
    kl_divergence,
    probability_distribution,
)
from yolov8.data.drift_store import DriftStore
from yolov8.utils.data.image_extensions import iter_image_files


logger = logging.getLogger(__name__)


class DriftAnalysisCancelled(RuntimeError):
    """Raised when a caller explicitly cancels a running analysis."""


class DriftTracker:
    """Extract dataset evidence and compare image-domain distributions."""

    def __init__(
        self,
        bins: Optional[int] = None,
        cfg: Any = None,
        *,
        store: DriftStore | None = None,
    ) -> None:
        self.cfg = cfg
        self.settings = DriftSettings.from_config(cfg)
        if bins is not None:
            self.settings = replace(
                self.settings,
                bins=self._normalize_bins(bins),
            )
        self.bins = self.settings.bins
        self.store = store or DriftStore(self.settings)

    def _normalize_bins(self, bins: Any) -> int:
        try:
            value = int(bins)
        except (TypeError, ValueError):
            return self.settings.bins
        return max(1, min(value, 512))

    def _normalize_max_samples(self, max_samples: Any) -> int:
        try:
            value = int(max_samples)
        except (TypeError, ValueError):
            return self.settings.max_samples
        return max(1, value)

    def _as_probability_distribution(self, values) -> np.ndarray:
        return probability_distribution(values, epsilon=self.settings.epsilon)

    @staticmethod
    def _normalized_histogram(
        image: np.ndarray,
        channel: int,
        bins: int,
        value_range: tuple[float, float],
    ) -> np.ndarray:
        histogram = cv2.calcHist(
            [image], [channel], None, [bins], list(value_range)
        ).reshape(-1)
        total = float(histogram.sum())
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError("图像通道直方图为空")
        return histogram.astype(np.float64) / total

    def _aspect_ratio_histogram(self, width: int, height: int) -> np.ndarray:
        if width <= 0 or height <= 0:
            raise ValueError("图像尺寸无效")
        ratio = math.log2(width / height)
        lower = self.settings.aspect_ratio_log_min
        upper = self.settings.aspect_ratio_log_max
        clipped = min(upper, max(lower, ratio))
        position = (clipped - lower) / (upper - lower)
        index = min(self.bins - 1, int(position * self.bins))
        histogram = np.zeros(self.bins, dtype=np.float64)
        histogram[index] = 1.0
        return histogram

    def _calc_hist_features(self, img_path: str | Path) -> np.ndarray | None:
        """Return weighted HSV and aspect-ratio distributions for one image."""
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            return None
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        height, width = image.shape[:2]
        components = (
            self._normalized_histogram(hsv, 0, self.bins, (0.0, 180.0)),
            self._normalized_histogram(hsv, 1, self.bins, (0.0, 256.0)),
            self._normalized_histogram(hsv, 2, self.bins, (0.0, 256.0)),
            self._aspect_ratio_histogram(width, height),
        )
        weighted = [
            component * weight
            for component, weight in zip(
                components, self.settings.feature_weights, strict=True
            )
        ]
        return np.concatenate(weighted)

    def _sample_files(
        self,
        files: list[Path],
        max_samples: int,
    ) -> list[Path]:
        ordered = sorted(files, key=lambda path: path.as_posix().lower())
        if len(ordered) <= max_samples:
            return ordered
        sampler = random.Random(self.settings.random_seed)
        selected = sampler.sample(ordered, max_samples)
        return sorted(selected, key=lambda path: path.as_posix().lower())

    def analyze_evidence(
        self,
        dir_path: str | Path,
        max_samples: Optional[int] = None,
        *,
        should_cancel: Callable[[], bool] | None = None,
    ) -> DistributionEvidence:
        """Analyze one directory and retain coverage and per-file failures."""
        directory = Path(dir_path).expanduser()
        if not directory.exists():
            raise FileNotFoundError(f"图像目录不存在: {directory}")
        if not directory.is_dir():
            raise NotADirectoryError(f"图像路径不是目录: {directory}")

        files = list(
            iter_image_files(
                directory,
                recursive=self.settings.recursive,
                config=self.cfg,
            )
        )
        if not files:
            raise ValueError(f"目录 {directory} 中没有找到支持的图像。")

        limit = self._normalize_max_samples(
            self.settings.max_samples if max_samples is None else max_samples
        )
        sampled = self._sample_files(files, limit)
        logger.info(
            "[DriftTracker] 分析目录 %s：总计 %d，抽样 %d",
            directory,
            len(files),
            len(sampled),
        )

        vectors: list[np.ndarray] = []
        failures: list[dict[str, str]] = []
        for path in sampled:
            if should_cancel is not None and should_cancel():
                raise DriftAnalysisCancelled("数据漂移分析已取消")
            try:
                feature = self._calc_hist_features(path)
                if feature is None:
                    raise ValueError("OpenCV 无法解码图像")
                vector = self._as_probability_distribution(feature)
                if vectors and vector.shape != vectors[0].shape:
                    raise ValueError("图像特征维度与当前批次不一致")
                vectors.append(vector)
            except (cv2.error, OSError, ValueError) as exc:
                if len(failures) < self.settings.max_failure_records:
                    failures.append(
                        {
                            "path": str(path),
                            "stage": "feature_extraction",
                            "reason": str(exc),
                        }
                    )

        if len(vectors) < self.settings.min_successful_samples:
            raise ValueError(
                "可读取图像数量不足："
                f"{len(vectors)}/{self.settings.min_successful_samples}"
            )
        distribution = self._as_probability_distribution(
            np.asarray(vectors, dtype=np.float64).mean(axis=0)
        )
        return DistributionEvidence(
            directory=str(directory.resolve()),
            distribution=distribution,
            total_images=len(files),
            sampled_images=len(sampled),
            successful_images=len(vectors),
            sampled_paths=tuple(str(path) for path in sampled),
            failures=tuple(failures),
            feature_signature=self.settings.feature_signature,
            feature_vectors=tuple(vectors),
        )

    def analyze_distribution(
        self,
        dir_path: str | Path,
        max_samples: Optional[int] = None,
    ) -> np.ndarray:
        """Compatibility API returning only the normalized aggregate vector."""
        return self.analyze_evidence(dir_path, max_samples).distribution

    def calculate_kl_divergence(self, p, q) -> float:
        """Calculate directional KL divergence D_KL(P || Q)."""
        return kl_divergence(p, q, epsilon=self.settings.epsilon)

    def calculate_jensen_shannon_distance(self, p, q) -> float:
        """Calculate the symmetric, normalized Jensen-Shannon distance."""
        return jensen_shannon_distance(p, q, epsilon=self.settings.epsilon)

    @staticmethod
    def _assessment(level: str, status: str) -> str:
        if status != "ok":
            return "证据不足 (Inconclusive) - 请检查失败样本与覆盖率"
        if level == "severe":
            return "严重漂移 (Severe Drift) - 需要复核并评估重训"
        if level == "moderate":
            return "中度漂移 (Moderate Drift) - 建议补充代表性样本"
        return "分布稳定 (Stable)"

    def _compare_evidence(
        self,
        source: DistributionEvidence,
        target: DistributionEvidence,
        calibration: CalibrationResult | None = None,
    ) -> DriftComparison:
        if source.feature_signature != target.feature_signature:
            raise ValueError("源域与目标域的特征签名不一致")
        metrics = calculate_metrics(
            source.distribution,
            target.distribution,
            epsilon=self.settings.epsilon,
        )
        thresholds = calibration or calibrate_thresholds(
            source.feature_vectors, self.settings
        )
        primary_value = metrics[self.settings.primary_metric]
        evidence_sufficient = (
            source.coverage >= self.settings.minimum_coverage
            and target.coverage >= self.settings.minimum_coverage
            and source.successful_images >= self.settings.min_successful_samples
            and target.successful_images >= self.settings.min_successful_samples
        )
        if not evidence_sufficient:
            status = "inconclusive"
            level = "unknown"
        elif primary_value >= thresholds.severe_threshold:
            status = "ok"
            level = "severe"
        elif primary_value >= thresholds.warning_threshold:
            status = "ok"
            level = "moderate"
        else:
            status = "ok"
            level = "normal"
        return DriftComparison(
            source=source,
            target=target,
            metrics=metrics,
            primary_metric=self.settings.primary_metric,
            calibration=thresholds,
            status=status,
            level=level,
            assessment=self._assessment(level, status),
        )

    def compare_directories(
        self,
        source_dir: str | Path,
        target_dir: str | Path,
        *,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Compare two directories without persistence or external actions."""
        source = self.analyze_evidence(source_dir, should_cancel=should_cancel)
        target = self.analyze_evidence(target_dir, should_cancel=should_cancel)
        return self._compare_evidence(source, target).to_dict()

    def create_baseline(
        self,
        source_dir: str | Path,
        *,
        baseline_file: str | Path | None = None,
        overwrite: bool | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Build, calibrate, validate, and atomically persist a reference baseline."""
        source = self.analyze_evidence(source_dir, should_cancel=should_cancel)
        if should_cancel is not None and should_cancel():
            raise DriftAnalysisCancelled("数据漂移分析已取消")
        if source.coverage < self.settings.minimum_coverage:
            raise ValueError(
                "源域证据覆盖率不足，不能建立基线："
                f"{source.coverage:.1%} < {self.settings.minimum_coverage:.1%}"
            )
        calibration = calibrate_thresholds(source.feature_vectors, self.settings)
        payload = {
            "schema_version": 2,
            "created_at": source.created_at,
            "source": source.directory,
            "feature_signature": source.feature_signature,
            "primary_metric": self.settings.primary_metric,
            "distribution": source.distribution.tolist(),
            "evidence": source.to_dict(),
            "calibration": calibration.to_dict(),
        }
        path = self.store.save_baseline(
            payload,
            Path(baseline_file) if baseline_file is not None else None,
            overwrite=(
                self.settings.baseline_overwrite
                if overwrite is None
                else bool(overwrite)
            ),
        )
        payload["baseline_file"] = str(path)
        return payload

    def compare_to_baseline(
        self,
        target_dir: str | Path,
        *,
        baseline_file: str | Path | None = None,
        should_cancel: Callable[[], bool] | None = None,
        persist: bool | None = None,
        dispatch_actions: bool = True,
    ) -> dict[str, Any]:
        """Compare a target directory against a previously persisted baseline."""
        baseline = self.store.load_baseline(
            Path(baseline_file) if baseline_file is not None else None
        )
        source_meta = baseline.get("evidence", {})
        source = DistributionEvidence(
            directory=str(baseline.get("source") or ""),
            distribution=self._as_probability_distribution(baseline["distribution"]),
            total_images=int(source_meta.get("total_images", 0)),
            sampled_images=int(source_meta.get("sampled_images", 0)),
            successful_images=int(source_meta.get("successful_images", 0)),
            sampled_paths=tuple(source_meta.get("sampled_paths", [])),
            failures=tuple(source_meta.get("failures", [])),
            feature_signature=str(baseline["feature_signature"]),
            feature_vectors=(),
            created_at=str(baseline.get("created_at") or ""),
        )
        calibration_data = baseline.get("calibration", {})
        calibration = CalibrationResult(
            warning_threshold=float(calibration_data["warning_threshold"]),
            severe_threshold=float(calibration_data["severe_threshold"]),
            source=str(calibration_data["source"]),
            sample_count=int(calibration_data.get("sample_count", 0)),
            trial_count=int(calibration_data.get("trial_count", 0)),
            quantile_score=(
                None
                if calibration_data.get("quantile_score") is None
                else float(calibration_data["quantile_score"])
            ),
        )
        target = self.analyze_evidence(target_dir, should_cancel=should_cancel)
        if should_cancel is not None and should_cancel():
            raise DriftAnalysisCancelled("数据漂移分析已取消")
        comparison = self._compare_evidence(source, target, calibration)
        return self._finalize_monitoring(
            comparison,
            persist=self.settings.persist_reports if persist is None else persist,
            dispatch_actions=dispatch_actions,
        )

    def monitor_directories(
        self,
        source_dir: str | Path,
        target_dir: str | Path,
        *,
        should_cancel: Callable[[], bool] | None = None,
        persist: bool | None = None,
        dispatch_actions: bool = True,
    ) -> dict[str, Any]:
        """Run a full comparison with durable evidence and configured actions."""
        source = self.analyze_evidence(source_dir, should_cancel=should_cancel)
        target = self.analyze_evidence(target_dir, should_cancel=should_cancel)
        if should_cancel is not None and should_cancel():
            raise DriftAnalysisCancelled("数据漂移分析已取消")
        comparison = self._compare_evidence(source, target)
        return self._finalize_monitoring(
            comparison,
            persist=self.settings.persist_reports if persist is None else persist,
            dispatch_actions=dispatch_actions,
        )

    def _finalize_monitoring(
        self,
        comparison: DriftComparison,
        *,
        persist: bool,
        dispatch_actions: bool,
    ) -> dict[str, Any]:
        if persist:
            initial_payload = comparison.to_dict()
            report_path = self.store.persist_comparison(
                initial_payload,
                append_history=False,
            )
            comparison.report_path = str(report_path)

        if dispatch_actions:
            from yolov8.data.drift_actions import DriftActionDispatcher

            action_result = DriftActionDispatcher(self.settings, self.store).dispatch(
                comparison
            )
            comparison.alert = action_result["alert"]
            comparison.retrain = action_result["retrain"]

        payload = comparison.to_dict()
        if persist:
            report_path = self.store.persist_comparison(payload)
            payload["report_path"] = str(report_path)
        return payload


__all__ = ["DriftAnalysisCancelled", "DriftTracker"]
