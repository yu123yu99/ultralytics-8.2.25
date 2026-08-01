"""Public facade for hardware-free acceptance support."""

from yolov8.simulation.backend_degradation_drill import (
    BackendDegradationDrillCheck,
    BackendDegradationDrillError,
    BackendDegradationDrillReport,
    BackendDegradationDrillRunner,
    run_backend_degradation_drill,
)
from yolov8.simulation.capabilities import CapabilityInspector, ProbeResult, SuitePreflight
from yolov8.simulation.executor import (
    AcceptanceExecutionResult,
    AcceptanceExecutionSettings,
    CancellableAcceptanceExecutor,
    terminate_process_tree,
)
from yolov8.simulation.profile import (
    PytestSettings,
    RequirementSet,
    RetainedGap,
    SimulationAcceptanceProfile,
    SimulationProfileError,
    SimulationSuite,
    load_simulation_acceptance_profile,
)
from yolov8.simulation.runner import (
    AcceptanceRunResult,
    JUnitSummary,
    SimulationAcceptanceRunner,
    parse_junit_summary,
)
from yolov8.simulation.workspace import (
    SimulationProfileLocation,
    resolve_simulation_profile_location,
)

__all__ = [
    "AcceptanceRunResult",
    "AcceptanceExecutionResult",
    "AcceptanceExecutionSettings",
    "BackendDegradationDrillCheck",
    "BackendDegradationDrillError",
    "BackendDegradationDrillReport",
    "BackendDegradationDrillRunner",
    "CapabilityInspector",
    "CancellableAcceptanceExecutor",
    "JUnitSummary",
    "ProbeResult",
    "PytestSettings",
    "RequirementSet",
    "RetainedGap",
    "SimulationAcceptanceProfile",
    "SimulationAcceptanceRunner",
    "SimulationProfileLocation",
    "SimulationProfileError",
    "SimulationSuite",
    "SuitePreflight",
    "load_simulation_acceptance_profile",
    "parse_junit_summary",
    "resolve_simulation_profile_location",
    "run_backend_degradation_drill",
    "terminate_process_tree",
]
