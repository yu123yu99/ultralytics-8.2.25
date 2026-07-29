"""Statistics and atomic JSON reporting for the module registry."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from yolov8.utils.common.file import atomic_write
from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.model.module_registry_scanner import PathLike
from yolov8.utils.model.module_registry_types import (
    ModuleInfo,
    ModuleRegistrySettings,
    ModuleScanError,
)

logger = get_logger(__name__)


class ModuleRegistryReportingMixin:
    """Build stable snapshots and reports over scanner-owned state."""

    settings: ModuleRegistrySettings
    modules: dict[str, ModuleInfo]
    function_map: dict[str, list[str]]
    last_scan_errors: dict[str, ModuleScanError]
    _lock: Any

    def get_module_stats(self) -> dict[str, Any]:
        with self._lock:
            complexities = [
                function.complexity
                for module in self.modules.values()
                for function in module.functions
            ]
            return {
                "total_modules": len(self.modules),
                "total_functions": sum(
                    len(module.functions) for module in self.modules.values()
                ),
                "total_classes": sum(
                    len(module.classes) for module in self.modules.values()
                ),
                "total_lines_of_code": sum(
                    module.lines_of_code for module in self.modules.values()
                ),
                "duplicate_functions": sum(
                    1 for modules in self.function_map.values() if len(set(modules)) > 1
                ),
                "average_complexity": (
                    round(sum(complexities) / len(complexities), 2)
                    if complexities
                    else 0
                ),
                "high_complexity_functions": sum(
                    complexity > self.settings.high_complexity_threshold
                    for complexity in complexities
                ),
                "modules_with_no_docs": sum(
                    not module.description for module in self.modules.values()
                ),
                "scan_errors": len(self.last_scan_errors),
            }

    def export_report(self, output_path: PathLike) -> None:
        with self._lock:
            report = {
                "timestamp": datetime.now().isoformat(),
                "stats": self.get_module_stats(),
                "modules": {
                    name: {
                        "path": info.path,
                        "functions": len(info.functions),
                        "classes": len(info.classes),
                        "dependencies": sorted(info.dependencies),
                        "lines_of_code": info.lines_of_code,
                        "description": info.description,
                    }
                    for name, info in sorted(self.modules.items())
                },
                "duplicates": [
                    {
                        "function": duplicate.function_name,
                        "modules": duplicate.modules,
                        "similarity": duplicate.similarity_score,
                        "recommendation": duplicate.recommendation,
                    }
                    for duplicate in self.find_duplicate_functions()
                ],
                "consolidation_suggestions": [
                    {
                        "target_module": suggestion.target_module,
                        "source_modules": suggestion.source_modules,
                        "functions_to_move": suggestion.functions_to_move,
                        "effort": suggestion.estimated_effort,
                        "risk": suggestion.risk_level,
                        "benefits": suggestion.benefits,
                        "issues": suggestion.potential_issues,
                    }
                    for suggestion in self.suggest_consolidation()
                ],
                "scan_errors": [
                    {
                        "path": error.path,
                        "error_type": error.error_type,
                        "message": error.message,
                    }
                    for _, error in sorted(self.last_scan_errors.items())
                ],
            }

        destination = Path(output_path)
        payload = json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
        if not atomic_write(destination, payload + "\n", encoding="utf-8"):
            raise OSError(f"模块分析报告写入失败: {destination}")
        logger.info("Module analysis report exported to: %s", destination)


__all__ = ["ModuleRegistryReportingMixin"]
