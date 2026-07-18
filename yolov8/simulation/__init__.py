"""Hardware-free acceptance profile support."""

from yolov8.simulation.acceptance import (
    AcceptanceExecutionResult,
    AcceptanceExecutionSettings,
    AcceptanceRunResult,
    CapabilityInspector,
    CancellableAcceptanceExecutor,
    JUnitSummary,
    SimulationAcceptanceProfile,
    SimulationAcceptanceRunner,
    SimulationProfileError,
    SuitePreflight,
    load_simulation_acceptance_profile,
    parse_junit_summary,
    terminate_process_tree,
)

__all__ = [
    "AcceptanceExecutionResult",
    "AcceptanceExecutionSettings",
    "AcceptanceRunResult",
    "CapabilityInspector",
    "CancellableAcceptanceExecutor",
    "JUnitSummary",
    "SimulationAcceptanceProfile",
    "SimulationAcceptanceRunner",
    "SimulationProfileError",
    "SuitePreflight",
    "load_simulation_acceptance_profile",
    "parse_junit_summary",
    "terminate_process_tree",
]
