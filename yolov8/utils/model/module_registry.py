"""Public compatibility facade for the static Python module registry."""

from __future__ import annotations

from yolov8.utils.model.module_analyzer import (
    ModuleAnalysisError,
    ModuleAnalyzer,
)
from yolov8.utils.model.module_duplication_analyzer import (
    ModuleDuplicationAnalyzerMixin,
)
from yolov8.utils.model.module_registry_reporting import (
    ModuleRegistryReportingMixin,
)
from yolov8.utils.model.module_registry_scanner import (
    ModuleNameCollisionError,
    ModuleRegistryScanner,
)
from yolov8.utils.model.module_registry_types import (
    ConsolidationSuggestion,
    DuplicationReport,
    FunctionInfo,
    ModuleInfo,
    ModuleRegistrySettings,
    ModuleScanError,
)


class ModuleRegistry(
    ModuleRegistryReportingMixin,
    ModuleDuplicationAnalyzerMixin,
    ModuleRegistryScanner,
):
    """Scan Python modules and provide duplicate/dependency reports."""


__all__ = [
    "ConsolidationSuggestion",
    "DuplicationReport",
    "FunctionInfo",
    "ModuleAnalysisError",
    "ModuleAnalyzer",
    "ModuleInfo",
    "ModuleNameCollisionError",
    "ModuleRegistry",
    "ModuleRegistrySettings",
    "ModuleScanError",
]
