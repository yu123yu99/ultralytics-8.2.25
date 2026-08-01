"""Health checks and automatic fallback for production inference backends."""

from __future__ import annotations

from dataclasses import dataclass, replace
import importlib.util
from typing import Callable

from yolov8.core.inference.backend_policy_config import (
    ProductionBackendCandidate,
    ProductionBackendPolicySettings,
)
from yolov8.utils.device_resolution import torch_cuda_is_usable
from yolov8.utils.system.model_artifact_contract import (
    DETECTION_TASK,
    compare_artifact_contract,
    inspect_model_artifact,
)


_BACKEND_DEPENDENCIES = {
    "onnx": "onnxruntime",
    "openvino": "openvino",
    "pytorch": "torch",
    "tensorrt": "tensorrt",
}


@dataclass(frozen=True)
class BackendCandidateHealth:
    """Read-only readiness result for one configured candidate."""

    candidate: ProductionBackendCandidate
    status: str
    detail: str

    @property
    def eligible(self) -> bool:
        return self.status in {"ready", "ready_emergency", "ready_experimental"}


@dataclass(frozen=True)
class BackendPolicySelection:
    """Selected candidate and complete startup diagnostics."""

    candidate: ProductionBackendCandidate
    degraded: bool
    attempts: tuple[BackendCandidateHealth, ...]


class BackendPolicyError(RuntimeError):
    """Raised when no configured automatic backend can be loaded."""

    def __init__(self, attempts: tuple[BackendCandidateHealth, ...]):
        self.attempts = attempts
        details = "; ".join(
            f"{item.candidate.backend}={item.status}({item.detail})"
            for item in attempts
        )
        super().__init__(f"没有可用的自动推理后端: {details or '未配置候选'}")


DependencyChecker = Callable[[str], tuple[bool, str]]
DeviceChecker = Callable[[str], tuple[bool, str]]
CandidateLoader = Callable[[ProductionBackendCandidate], None]


def _default_dependency_checker(backend: str) -> tuple[bool, str]:
    module_name = _BACKEND_DEPENDENCIES[backend]
    available = importlib.util.find_spec(module_name) is not None
    detail = (
        f"依赖 {module_name} 可用"
        if available
        else f"缺少运行时依赖 {module_name}"
    )
    return available, detail


def _default_device_checker(device: str) -> tuple[bool, str]:
    normalized = str(device).strip().casefold()
    if normalized == "cpu":
        return True, "CPU 可用"
    if normalized.startswith("cuda") or normalized.isdigit():
        try:
            import torch
        except ImportError:
            return False, "CUDA 检查需要 torch"
        if not torch_cuda_is_usable(torch):
            return False, "CUDA 当前不可用"
        if ":" in normalized:
            try:
                device_index = int(normalized.rsplit(":", 1)[1])
            except ValueError:
                return False, f"无效 CUDA 设备: {device}"
        elif normalized.isdigit():
            device_index = int(normalized)
        else:
            device_index = 0
        device_count = int(torch.cuda.device_count())
        if device_index >= device_count:
            return False, f"CUDA 设备越界: {device_index} >= {device_count}"
        return True, f"CUDA 设备 {device_index} 可用"
    if normalized.startswith("mps"):
        try:
            import torch
        except ImportError:
            return False, "MPS 检查需要 torch"
        available = bool(
            getattr(getattr(torch, "backends", None), "mps", None)
            and torch.backends.mps.is_available()
        )
        return available, "MPS 可用" if available else "MPS 当前不可用"
    return False, f"不支持的运行设备: {device}"


class ProductionBackendPolicy:
    """Inspect configured candidates and load the first eligible backend."""

    def __init__(
        self,
        settings: ProductionBackendPolicySettings,
        *,
        dependency_checker: DependencyChecker = _default_dependency_checker,
        device_checker: DeviceChecker = _default_device_checker,
    ):
        self.settings = settings
        self._dependency_checker = dependency_checker
        self._device_checker = device_checker

    @classmethod
    def from_config(cls, config) -> "ProductionBackendPolicy":
        return cls(ProductionBackendPolicySettings.from_config(config))

    def inspect(self) -> tuple[BackendCandidateHealth, ...]:
        return tuple(self._inspect_candidate(candidate) for candidate in self.settings.candidates)

    def _inspect_candidate(
        self,
        candidate: ProductionBackendCandidate,
    ) -> BackendCandidateHealth:
        if not candidate.enabled:
            return BackendCandidateHealth(candidate, "disabled", "候选已禁用")
        if candidate.admission == "production" and candidate.acceptance != "passed":
            return BackendCandidateHealth(
                candidate,
                "blocked",
                "生产候选没有通过后端验收",
            )
        if candidate.admission == "emergency" and not self.settings.enable_emergency_fallback:
            return BackendCandidateHealth(
                candidate,
                "blocked",
                "应急回退未启用",
            )
        if candidate.admission == "experimental":
            if not self.settings.allow_experimental_automatic:
                return BackendCandidateHealth(
                    candidate,
                    "blocked",
                    "实验后端禁止自动加载",
                )
            if candidate.acceptance != "passed":
                return BackendCandidateHealth(
                    candidate,
                    "blocked",
                    "实验后端没有通过后端验收",
                )
        if not candidate.artifact.exists():
            return BackendCandidateHealth(
                candidate,
                "missing",
                f"模型产物不存在: {candidate.artifact}",
            )

        dependency_ready, dependency_detail = self._dependency_checker(candidate.backend)
        if not dependency_ready:
            return BackendCandidateHealth(
                candidate,
                "unavailable",
                dependency_detail,
            )
        device_ready, device_detail = self._device_checker(candidate.device)
        if not device_ready:
            return BackendCandidateHealth(candidate, "unavailable", device_detail)

        if self.settings.health_check_on_startup:
            try:
                contract = inspect_model_artifact(candidate.artifact)
                comparison = compare_artifact_contract(
                    contract,
                    expected_task=DETECTION_TASK,
                    expected_input_size=self.settings.expected_input_size,
                )
            except Exception as exc:
                return BackendCandidateHealth(
                    candidate,
                    "incompatible",
                    f"模型产物健康检查失败: {exc}",
                )
            if contract.backend != candidate.backend:
                return BackendCandidateHealth(
                    candidate,
                    "incompatible",
                    f"产物后端不一致: {contract.backend} != {candidate.backend}",
                )
            if not comparison.compatible:
                return BackendCandidateHealth(
                    candidate,
                    "incompatible",
                    "; ".join(comparison.issues),
                )

        status = {
            "production": "ready",
            "emergency": "ready_emergency",
            "experimental": "ready_experimental",
        }[candidate.admission]
        acceptance_detail = (
            "验收通过"
            if candidate.acceptance == "passed"
            else f"验收状态 {candidate.acceptance}"
        )
        return BackendCandidateHealth(
            candidate,
            status,
            f"{acceptance_detail}; {dependency_detail}; {device_detail}",
        )

    def load(self, loader: CandidateLoader) -> BackendPolicySelection:
        eligible_statuses = ["ready"]
        if self.settings.enable_emergency_fallback:
            eligible_statuses.append("ready_emergency")
        if self.settings.allow_experimental_automatic:
            eligible_statuses.append("ready_experimental")

        return self._load_for_statuses(loader, tuple(eligible_statuses))

    def load_production(self, loader: CandidateLoader) -> BackendPolicySelection:
        """Load only accepted production candidates during degraded recovery."""

        return self._load_for_statuses(loader, ("ready",))

    def _load_for_statuses(
        self,
        loader: CandidateLoader,
        eligible_statuses: tuple[str, ...],
    ) -> BackendPolicySelection:
        reports = list(self.inspect())

        for target_status in eligible_statuses:
            for index, report in enumerate(reports):
                if report.status != target_status:
                    continue
                try:
                    loader(report.candidate)
                except Exception as exc:
                    reports[index] = replace(
                        report,
                        status="load_failed",
                        detail=f"模型加载失败: {exc}",
                    )
                    continue
                reports[index] = replace(
                    report,
                    status="selected",
                    detail=f"已选择 {report.candidate.backend}",
                )
                return BackendPolicySelection(
                    candidate=report.candidate,
                    degraded=target_status != "ready",
                    attempts=tuple(reports),
                )
        raise BackendPolicyError(tuple(reports))


__all__ = [
    "BackendCandidateHealth",
    "BackendPolicyError",
    "BackendPolicySelection",
    "ProductionBackendPolicy",
]
