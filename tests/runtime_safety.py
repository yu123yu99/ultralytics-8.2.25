"""Central opt-in safety gates for side-effecting pytest scenarios."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pytest


@dataclass(frozen=True, slots=True)
class RuntimeSafetyGate:
    marker: str
    environment_variable: str
    activity: str

    def enabled(self, environment: Mapping[str, str]) -> bool:
        return environment.get(self.environment_variable) == "1"

    @property
    def skip_reason(self) -> str:
        return (
            f"{self.activity} is disabled by default; set "
            f"{self.environment_variable}=1 to authorize it explicitly"
        )


RUNTIME_SAFETY_GATES = (
    RuntimeSafetyGate(
        marker="real_training",
        environment_variable="YOLOV8_RUN_REAL_TRAINING_TESTS",
        activity="real training or distillation",
    ),
    RuntimeSafetyGate(
        marker="real_export",
        environment_variable="YOLOV8_RUN_REAL_EXPORT_TESTS",
        activity="real model export or conversion",
    ),
    RuntimeSafetyGate(
        marker="external_network",
        environment_variable="YOLOV8_RUN_NETWORK_TESTS",
        activity="external network access or model download",
    ),
)


def apply_runtime_safety_gates(
    items: Sequence[Any],
    *,
    environment: Mapping[str, str] | None = None,
) -> None:
    """Skip marked tests unless every requested side effect is explicitly enabled."""
    active_environment = os.environ if environment is None else environment
    for item in items:
        for gate in RUNTIME_SAFETY_GATES:
            if item.get_closest_marker(gate.marker) is None:
                continue
            if not gate.enabled(active_environment):
                item.add_marker(pytest.mark.skip(reason=gate.skip_reason))


__all__ = ["RUNTIME_SAFETY_GATES", "RuntimeSafetyGate", "apply_runtime_safety_gates"]
