"""Capability and asset preflight checks for simulation acceptance."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Callable, Mapping

from yolov8.simulation.profile import SimulationSuite


@dataclass(frozen=True)
class ProbeResult:
    available: bool
    detail: str


@dataclass(frozen=True)
class SuitePreflight:
    suite_id: str
    available: bool
    issues: tuple[str, ...]


class CapabilityInspector:
    """Check modules, assets, and runtime capabilities required by a suite."""

    def __init__(
        self,
        project_root: Path,
        *,
        module_finder: Callable[[str], Any] = find_spec,
        probes: Mapping[str, Callable[[], ProbeResult]] | None = None,
    ) -> None:
        self.project_root = project_root
        self._module_finder = module_finder
        self._probes = dict(probes or self._default_probes())

    @staticmethod
    def _default_probes() -> Mapping[str, Callable[[], ProbeResult]]:
        return {
            "cuda": CapabilityInspector._probe_cuda,
            "ffmpeg": CapabilityInspector._probe_ffmpeg,
            "mediamtx": CapabilityInspector._probe_mediamtx,
        }

    @staticmethod
    def _probe_cuda() -> ProbeResult:
        try:
            import torch

            available = bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
            detail = torch.cuda.get_device_name(0) if available else "CUDA device unavailable"
            return ProbeResult(available, detail)
        except Exception as exc:
            return ProbeResult(False, f"CUDA probe failed: {exc}")

    @staticmethod
    def _probe_ffmpeg() -> ProbeResult:
        try:
            from yolov8.core.local_rtsp_fixture import resolve_ffmpeg_binary

            path = Path(resolve_ffmpeg_binary())
            return ProbeResult(path.is_file(), str(path))
        except Exception as exc:
            return ProbeResult(False, f"ffmpeg probe failed: {exc}")

    @staticmethod
    def _probe_mediamtx() -> ProbeResult:
        try:
            from yolov8.core.local_rtsp_fixture import resolve_mediamtx_binary

            path = Path(resolve_mediamtx_binary())
            return ProbeResult(path.is_file(), str(path))
        except Exception as exc:
            return ProbeResult(False, f"MediaMTX probe failed: {exc}")

    def inspect(self, suite: SimulationSuite) -> SuitePreflight:
        issues: list[str] = []
        for module_name in suite.requirements.modules:
            try:
                available = self._module_finder(module_name) is not None
            except (ImportError, ModuleNotFoundError, ValueError):
                available = False
            if not available:
                issues.append(f"missing module: {module_name}")
        for relative_path in suite.requirements.paths:
            candidate = (self.project_root / relative_path).resolve()
            if not candidate.exists():
                issues.append(f"missing path: {relative_path}")
        for capability in suite.requirements.capabilities:
            probe = self._probes.get(capability)
            if probe is None:
                issues.append(f"unknown capability probe: {capability}")
                continue
            result = probe()
            if not result.available:
                issues.append(f"unavailable capability: {capability} ({result.detail})")
        return SuitePreflight(suite_id=suite.suite_id, available=not issues, issues=tuple(issues))


__all__ = ["CapabilityInspector", "ProbeResult", "SuitePreflight"]
