"""Read-only multi-backend detection parity and performance acceptance."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import statistics
import time
from typing import Any

from scipy.optimize import linear_sum_assignment

from yolov8.optimization.backend_acceptance_config import (
    BackendAcceptanceSettings,
)
from yolov8.utils.auto_tuner_backends import normalize_backend
from yolov8.utils.system.model_artifact_contract import (
    DETECTION_TASK,
    ModelArtifactContract,
    compare_artifact_contract,
    compare_artifact_contracts,
    inspect_model_artifact,
)


_IMAGE_SUFFIXES = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".webp"})
_MEBIBYTE = 1024 * 1024


@dataclass(frozen=True)
class BackendPerformanceResult:
    backend: str
    artifact: str
    device: str
    sample_count: int
    warmup_runs: int
    benchmark_runs: int
    elapsed_seconds: float
    throughput_fps: float
    latency_ms_mean: float
    latency_ms_p50: float
    latency_ms_p95: float
    latency_ms_min: float
    latency_ms_max: float
    gpu_memory_baseline_mb: float | None
    gpu_memory_peak_mb: float | None
    gpu_memory_delta_mb: float | None
    error: str | None = None


@dataclass(frozen=True)
class BackendParityResult:
    backend: str
    reference_backend: str
    matched_detections: int
    reference_detections: int
    match_ratio: float
    box_iou_mean: float
    box_iou_min: float
    confidence_delta_mean: float
    confidence_delta_max: float
    accepted: bool
    issues: tuple[str, ...]


@dataclass(frozen=True)
class MultiBackendAcceptanceReport:
    reference_backend: str
    image_paths: tuple[str, ...]
    contracts: Mapping[str, ModelArtifactContract]
    performance: tuple[BackendPerformanceResult, ...]
    parity: tuple[BackendParityResult, ...]
    contract_issues: tuple[str, ...]
    accepted: bool
    fastest_backend: str | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "reference_backend": self.reference_backend,
            "image_paths": list(self.image_paths),
            "contracts": {
                backend: {
                    **asdict(contract),
                    "path": str(contract.path),
                }
                for backend, contract in self.contracts.items()
            },
            "performance": [asdict(result) for result in self.performance],
            "parity": [asdict(result) for result in self.parity],
            "contract_issues": list(self.contract_issues),
            "accepted": self.accepted,
            "fastest_backend": self.fastest_backend,
        }


@dataclass(frozen=True)
class _Detection:
    class_id: int
    confidence: float
    box: tuple[float, float, float, float]


@dataclass(frozen=True)
class _BackendExecution:
    performance: BackendPerformanceResult
    snapshots: Mapping[str, tuple[_Detection, ...]]


class _ConfigView:
    def __init__(self, config: Any, overrides: Mapping[str, Any]) -> None:
        self._config = config
        self._overrides = dict(overrides)

    def get(self, key: str, default: Any = None) -> Any:
        if key in self._overrides:
            return self._overrides[key]
        try:
            return self._config.get(key, default)
        except TypeError:
            return self._config.get(key, default=default)


class MultiBackendAcceptanceRunner:
    """Benchmark explicit artifacts without invoking any export operation."""

    def __init__(
        self,
        config: Any,
        *,
        settings: BackendAcceptanceSettings | None = None,
        engine_factory: Callable[[Any], Any] | None = None,
        clock: Callable[[], float] | None = None,
        contract_inspector: Callable[[str | Path], ModelArtifactContract] | None = None,
        memory_reader: Callable[[str], float | None] | None = None,
        synchronizer: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config
        self.settings = settings or BackendAcceptanceSettings.from_config(config)
        self._engine_factory = engine_factory or self._default_engine_factory
        self._clock = clock or time.perf_counter
        self._contract_inspector = contract_inspector or inspect_model_artifact
        self._memory_reader = memory_reader or self._read_gpu_memory_mb
        self._synchronizer = synchronizer or self._synchronize

    def run(
        self,
        artifacts: Mapping[str, str | Path],
        image_inputs: Sequence[str | Path],
        *,
        reference_backend: str | None = None,
    ) -> MultiBackendAcceptanceReport:
        resolved_artifacts = self._resolve_artifacts(artifacts)
        image_paths = self._resolve_images(image_inputs)
        reference = normalize_backend(
            reference_backend or self.settings.reference_backend
        )
        if reference not in resolved_artifacts:
            raise ValueError(f"参考后端未提供产物: {reference}")

        contracts: dict[str, ModelArtifactContract] = {}
        contract_issues: list[str] = []
        for backend, artifact in resolved_artifacts.items():
            contract = self._contract_inspector(artifact)
            contracts[backend] = contract
            comparison = compare_artifact_contract(
                contract,
                expected_task=DETECTION_TASK,
                expected_input_size=self.settings.imgsz,
            )
            contract_issues.extend(
                f"{backend}: {issue}" for issue in comparison.issues
            )
        cross_backend = compare_artifact_contracts(tuple(contracts.values()))
        contract_issues.extend(cross_backend.issues)

        executions: dict[str, _BackendExecution] = {}
        performance: list[BackendPerformanceResult] = []
        for backend, artifact in resolved_artifacts.items():
            try:
                execution = self._run_backend(backend, artifact, image_paths)
            except Exception as exc:
                result = self._failed_performance(
                    backend,
                    artifact,
                    len(image_paths),
                    str(exc),
                )
                performance.append(result)
                executions[backend] = _BackendExecution(result, {})
            else:
                performance.append(execution.performance)
                executions[backend] = execution

        parity = self._compare_all(executions, reference, image_paths)
        successful = [
            result
            for result in performance
            if result.error is None and result.throughput_fps > 0
        ]
        fastest = (
            max(successful, key=lambda result: result.throughput_fps).backend
            if successful
            else None
        )
        accepted = (
            not contract_issues
            and len(successful) == len(resolved_artifacts)
            and all(result.accepted for result in parity)
        )
        return MultiBackendAcceptanceReport(
            reference_backend=reference,
            image_paths=tuple(str(path) for path in image_paths),
            contracts=contracts,
            performance=tuple(performance),
            parity=tuple(parity),
            contract_issues=tuple(contract_issues),
            accepted=accepted,
            fastest_backend=fastest,
        )

    def _run_backend(
        self,
        backend: str,
        artifact: Path,
        image_paths: Sequence[Path],
    ) -> _BackendExecution:
        device = self.settings.device_for(backend)
        overrides: dict[str, Any] = {}
        if self.settings.isolate_model_cache:
            overrides["inference.model_cache_enabled"] = False
        if self.settings.clear_cuda_cache_between_backends:
            overrides["inference.clear_cuda_cache_on_release"] = True
        engine = self._engine_factory(_ConfigView(self.config, overrides))
        baseline_memory = self._memory_reader(device)
        peak_memory = baseline_memory
        snapshots: dict[str, tuple[_Detection, ...]] = {}
        try:
            engine.load_model(str(artifact), runtime_device=device)
            for index in range(self.settings.warmup_runs):
                self._predict(engine, image_paths[index % len(image_paths)], device)
                peak_memory = _max_optional(
                    peak_memory,
                    self._memory_reader(device),
                )

            for image_path in image_paths:
                result = self._predict(engine, image_path, device)
                snapshots[str(image_path)] = _detections_from_result(result)
                peak_memory = _max_optional(
                    peak_memory,
                    self._memory_reader(device),
                )

            latencies_ms: list[float] = []
            self._synchronizer(device)
            started_all = self._clock()
            for index in range(self.settings.benchmark_runs):
                image_path = image_paths[index % len(image_paths)]
                self._synchronizer(device)
                started = self._clock()
                self._predict(engine, image_path, device)
                self._synchronizer(device)
                elapsed_ms = (self._clock() - started) * 1000.0
                if not math.isfinite(elapsed_ms) or elapsed_ms <= 0:
                    raise RuntimeError("后端基准产生了无效计时")
                latencies_ms.append(elapsed_ms)
                peak_memory = _max_optional(
                    peak_memory,
                    self._memory_reader(device),
                )
            self._synchronizer(device)
            elapsed_seconds = self._clock() - started_all
            if not math.isfinite(elapsed_seconds) or elapsed_seconds <= 0:
                raise RuntimeError("后端总基准耗时无效")
        finally:
            engine.release()
            if self.settings.clear_cuda_cache_between_backends:
                self._clear_cuda_cache(device)

        memory_delta = (
            max(0.0, peak_memory - baseline_memory)
            if baseline_memory is not None and peak_memory is not None
            else None
        )
        performance = BackendPerformanceResult(
            backend=backend,
            artifact=str(artifact),
            device=device,
            sample_count=len(image_paths),
            warmup_runs=self.settings.warmup_runs,
            benchmark_runs=self.settings.benchmark_runs,
            elapsed_seconds=elapsed_seconds,
            throughput_fps=self.settings.benchmark_runs / elapsed_seconds,
            latency_ms_mean=statistics.fmean(latencies_ms),
            latency_ms_p50=_percentile(latencies_ms, 0.50),
            latency_ms_p95=_percentile(latencies_ms, 0.95),
            latency_ms_min=min(latencies_ms),
            latency_ms_max=max(latencies_ms),
            gpu_memory_baseline_mb=baseline_memory,
            gpu_memory_peak_mb=peak_memory,
            gpu_memory_delta_mb=memory_delta,
        )
        return _BackendExecution(performance, snapshots)

    def _predict(self, engine: Any, image_path: Path, device: str) -> Any:
        return engine.predict(
            source=str(image_path),
            imgsz=self.settings.imgsz,
            conf=self.settings.conf,
            iou=self.settings.iou,
            rect=self.settings.rectangular_inference,
            device=device,
            save=False,
            verbose=False,
        )

    def _compare_all(
        self,
        executions: Mapping[str, _BackendExecution],
        reference: str,
        image_paths: Sequence[Path],
    ) -> list[BackendParityResult]:
        reference_execution = executions[reference]
        results: list[BackendParityResult] = []
        for backend, execution in executions.items():
            if reference_execution.performance.error is not None:
                results.append(
                    self._failed_parity(
                        backend,
                        reference,
                        f"参考后端失败: {reference_execution.performance.error}",
                    )
                )
            elif execution.performance.error is not None:
                results.append(
                    self._failed_parity(
                        backend,
                        reference,
                        f"后端失败: {execution.performance.error}",
                    )
                )
            elif backend == reference:
                reference_count = sum(
                    sum(
                        detection.confidence
                        >= self.settings.parity_confidence_floor
                        for detection in reference_execution.snapshots[str(path)]
                    )
                    for path in image_paths
                )
                results.append(
                    BackendParityResult(
                        backend=backend,
                        reference_backend=reference,
                        matched_detections=reference_count,
                        reference_detections=reference_count,
                        match_ratio=1.0,
                        box_iou_mean=1.0,
                        box_iou_min=1.0,
                        confidence_delta_mean=0.0,
                        confidence_delta_max=0.0,
                        accepted=True,
                        issues=(),
                    )
                )
            else:
                results.append(
                    self._compare_backend(
                        backend,
                        reference,
                        reference_execution.snapshots,
                        execution.snapshots,
                        image_paths,
                    )
                )
        return results

    def _compare_backend(
        self,
        backend: str,
        reference: str,
        reference_snapshots: Mapping[str, tuple[_Detection, ...]],
        candidate_snapshots: Mapping[str, tuple[_Detection, ...]],
        image_paths: Sequence[Path],
    ) -> BackendParityResult:
        issues: list[str] = []
        matched = 0
        reference_count = 0
        ious: list[float] = []
        confidence_deltas: list[float] = []
        for image_path in image_paths:
            key = str(image_path)
            confidence_floor = self.settings.parity_confidence_floor
            expected = tuple(
                item
                for item in reference_snapshots[key]
                if item.confidence >= confidence_floor
            )
            actual = tuple(
                item
                for item in candidate_snapshots[key]
                if item.confidence >= confidence_floor
            )
            reference_count += len(expected)
            expected_counts = Counter(item.class_id for item in expected)
            actual_counts = Counter(item.class_id for item in actual)
            if (
                self.settings.strict_class_counts
                and expected_counts != actual_counts
            ):
                issues.append(
                    f"{image_path.name}: 类别计数不一致 "
                    f"(reference={dict(expected_counts)}, "
                    f"candidate={dict(actual_counts)}, "
                    f"confidence_floor={confidence_floor:.4f})"
                )
            image_matches = _match_detections(
                expected,
                actual,
                minimum_iou=self.settings.minimum_box_iou,
            )
            matched += len(image_matches)
            for expected_index, actual_index, box_iou in image_matches:
                ious.append(box_iou)
                confidence_deltas.append(
                    abs(
                        expected[expected_index].confidence
                        - actual[actual_index].confidence
                    )
                )

        match_ratio = (
            matched / reference_count if reference_count else 1.0
        )
        iou_mean = statistics.fmean(ious) if ious else (1.0 if not reference_count else 0.0)
        iou_min = min(ious) if ious else (1.0 if not reference_count else 0.0)
        confidence_mean = (
            statistics.fmean(confidence_deltas) if confidence_deltas else 0.0
        )
        confidence_max = max(confidence_deltas) if confidence_deltas else 0.0
        if match_ratio < self.settings.minimum_match_ratio:
            issues.append(
                "检测匹配率低于阈值: "
                f"{match_ratio:.4f} < {self.settings.minimum_match_ratio:.4f}"
            )
        if iou_min < self.settings.minimum_box_iou:
            issues.append(
                "最小框 IoU 低于阈值: "
                f"{iou_min:.4f} < {self.settings.minimum_box_iou:.4f}"
            )
        if confidence_max > self.settings.maximum_confidence_delta:
            issues.append(
                "最大置信度差高于阈值: "
                f"{confidence_max:.4f} > "
                f"{self.settings.maximum_confidence_delta:.4f}"
            )
        return BackendParityResult(
            backend=backend,
            reference_backend=reference,
            matched_detections=matched,
            reference_detections=reference_count,
            match_ratio=match_ratio,
            box_iou_mean=iou_mean,
            box_iou_min=iou_min,
            confidence_delta_mean=confidence_mean,
            confidence_delta_max=confidence_max,
            accepted=not issues,
            issues=tuple(issues),
        )

    def _resolve_artifacts(
        self,
        artifacts: Mapping[str, str | Path],
    ) -> dict[str, Path]:
        if not artifacts:
            raise ValueError("至少需要一个后端产物")
        resolved: dict[str, Path] = {}
        for backend, artifact in artifacts.items():
            normalized = normalize_backend(backend)
            if normalized in resolved:
                raise ValueError(f"后端产物重复: {normalized}")
            path = Path(artifact).expanduser().resolve()
            if not path.exists():
                raise FileNotFoundError(f"后端产物不存在: {path}")
            if not path.is_file() and not path.is_dir():
                raise ValueError(f"后端产物不可访问: {path}")
            self.settings.device_for(normalized)
            resolved[normalized] = path
        return resolved

    def _resolve_images(
        self,
        image_inputs: Sequence[str | Path],
    ) -> tuple[Path, ...]:
        candidates: list[Path] = []
        for raw_path in image_inputs:
            path = Path(raw_path).expanduser().resolve()
            if path.is_dir():
                candidates.extend(
                    item
                    for item in path.rglob("*")
                    if item.is_file() and item.suffix.casefold() in _IMAGE_SUFFIXES
                )
            elif path.is_file() and path.suffix.casefold() in _IMAGE_SUFFIXES:
                candidates.append(path)
            else:
                raise ValueError(f"图片输入不存在或格式不受支持: {path}")
        unique = tuple(sorted(dict.fromkeys(candidates)))
        if not unique:
            raise ValueError("未解析到可用的验收图片")
        return _select_images(
            unique,
            maximum_images=self.settings.maximum_images,
            strategy=self.settings.image_selection_strategy,
        )

    def _failed_performance(
        self,
        backend: str,
        artifact: Path,
        sample_count: int,
        error: str,
    ) -> BackendPerformanceResult:
        return BackendPerformanceResult(
            backend=backend,
            artifact=str(artifact),
            device=self.settings.device_for(backend),
            sample_count=sample_count,
            warmup_runs=self.settings.warmup_runs,
            benchmark_runs=self.settings.benchmark_runs,
            elapsed_seconds=0.0,
            throughput_fps=0.0,
            latency_ms_mean=0.0,
            latency_ms_p50=0.0,
            latency_ms_p95=0.0,
            latency_ms_min=0.0,
            latency_ms_max=0.0,
            gpu_memory_baseline_mb=None,
            gpu_memory_peak_mb=None,
            gpu_memory_delta_mb=None,
            error=error,
        )

    @staticmethod
    def _failed_parity(
        backend: str,
        reference: str,
        issue: str,
    ) -> BackendParityResult:
        return BackendParityResult(
            backend=backend,
            reference_backend=reference,
            matched_detections=0,
            reference_detections=0,
            match_ratio=0.0,
            box_iou_mean=0.0,
            box_iou_min=0.0,
            confidence_delta_mean=0.0,
            confidence_delta_max=0.0,
            accepted=False,
            issues=(issue,),
        )

    @staticmethod
    def _default_engine_factory(config: Any) -> Any:
        from yolov8.core.inference.inference_engine import InferenceEngine

        return InferenceEngine(config)

    def _read_gpu_memory_mb(self, device: str) -> float | None:
        if not self.settings.measure_gpu_memory:
            return None
        device_index = _cuda_device_index(device)
        if device_index is None:
            return None
        try:
            import torch

            if not torch.cuda.is_available():
                return None
            free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
        except Exception:
            return None
        return (total_bytes - free_bytes) / _MEBIBYTE

    @staticmethod
    def _synchronize(device: str) -> None:
        device_index = _cuda_device_index(device)
        if device_index is None:
            return
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize(device_index)
        except Exception:
            return

    @staticmethod
    def _clear_cuda_cache(device: str) -> None:
        if _cuda_device_index(device) is None:
            return
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            return


def _detections_from_result(result: Any) -> tuple[_Detection, ...]:
    detections = getattr(result, "detections", ()) or ()
    return tuple(
        _Detection(
            class_id=int(detection.class_id),
            confidence=float(detection.confidence),
            box=(
                float(detection.x1),
                float(detection.y1),
                float(detection.x2),
                float(detection.y2),
            ),
        )
        for detection in detections
    )


def _match_detections(
    expected: Sequence[_Detection],
    actual: Sequence[_Detection],
    *,
    minimum_iou: float,
) -> tuple[tuple[int, int, float], ...]:
    if not expected or not actual:
        return ()
    invalid_cost = 1_000_000.0
    iou_matrix: list[list[float]] = []
    cost_matrix: list[list[float]] = []
    for expected_detection in expected:
        iou_row: list[float] = []
        cost_row: list[float] = []
        for actual_detection in actual:
            box_iou = (
                _box_iou(expected_detection.box, actual_detection.box)
                if expected_detection.class_id == actual_detection.class_id
                else 0.0
            )
            iou_row.append(box_iou)
            cost_row.append(
                1.0 - box_iou
                if box_iou >= minimum_iou
                else invalid_cost
            )
        iou_matrix.append(iou_row)
        cost_matrix.append(cost_row)

    expected_indexes, actual_indexes = linear_sum_assignment(cost_matrix)
    matches = [
        (
            int(expected_index),
            int(actual_index),
            iou_matrix[expected_index][actual_index],
        )
        for expected_index, actual_index in zip(
            expected_indexes,
            actual_indexes,
            strict=True,
        )
        if cost_matrix[expected_index][actual_index] < invalid_cost
    ]
    return tuple(sorted(matches))


def _box_iou(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    intersection_width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    intersection_height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = intersection_width * intersection_height
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _percentile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _select_images(
    image_paths: Sequence[Path],
    *,
    maximum_images: int,
    strategy: str,
) -> tuple[Path, ...]:
    if len(image_paths) <= maximum_images:
        return tuple(image_paths)
    if strategy == "head":
        return tuple(image_paths[:maximum_images])
    if strategy != "evenly_spaced":
        raise ValueError(f"Unsupported image selection strategy: {strategy}")
    if maximum_images == 1:
        return (image_paths[len(image_paths) // 2],)
    last_index = len(image_paths) - 1
    divisor = maximum_images - 1
    return tuple(
        image_paths[index * last_index // divisor]
        for index in range(maximum_images)
    )


def _cuda_device_index(device: str) -> int | None:
    normalized = str(device).strip().casefold()
    if normalized.isdigit():
        return int(normalized)
    if normalized == "cuda":
        return 0
    if normalized.startswith("cuda:"):
        try:
            return int(normalized.split(":", maxsplit=1)[1])
        except ValueError:
            return None
    return None


def _max_optional(first: float | None, second: float | None) -> float | None:
    if first is None:
        return second
    if second is None:
        return first
    return max(first, second)


__all__ = [
    "BackendParityResult",
    "BackendPerformanceResult",
    "MultiBackendAcceptanceReport",
    "MultiBackendAcceptanceRunner",
]
