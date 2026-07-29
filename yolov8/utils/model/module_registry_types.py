"""Data contracts and validated settings for the Python module registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


@dataclass
class FunctionInfo:
    """Static information collected for one Python function."""

    name: str
    signature: str
    docstring: Optional[str]
    line_number: int
    complexity: int = 0
    hash_value: str = ""
    normalized_source: str = ""
    end_line_number: int = 0
    is_async: bool = False

    @property
    def lines_of_code(self) -> int:
        """Return the inclusive source span occupied by the function."""
        end_line = self.end_line_number or self.line_number
        return max(end_line - self.line_number + 1, 1)


@dataclass
class ModuleInfo:
    """Static information collected for one Python module."""

    name: str
    path: str
    functions: list[FunctionInfo] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)
    dependencies: set[str] = field(default_factory=set)
    imports: set[str] = field(default_factory=set)
    description: str = ""
    usage_count: int = 0
    last_modified: Optional[datetime] = None
    file_size: int = 0
    lines_of_code: int = 0

    def __post_init__(self) -> None:
        if self.last_modified is not None:
            return
        try:
            stat_result = Path(self.path).stat()
        except OSError:
            return
        self.last_modified = datetime.fromtimestamp(stat_result.st_mtime)
        self.file_size = stat_result.st_size


@dataclass(frozen=True)
class ModuleScanError:
    """One source file that could not be analyzed during the latest scan."""

    path: str
    error_type: str
    message: str


@dataclass
class DuplicationReport:
    """Evidence for a group of similarly implemented functions."""

    function_name: str
    modules: list[str]
    similarity_score: float
    recommendation: str
    impact_analysis: dict[str, Any]


@dataclass
class ConsolidationSuggestion:
    """A deterministic proposal for consolidating duplicate functions."""

    target_module: str
    source_modules: list[str]
    functions_to_move: list[str]
    estimated_effort: str
    risk_level: str
    benefits: list[str]
    potential_issues: list[str]


@dataclass(frozen=True)
class ModuleRegistrySettings:
    """Validated runtime settings loaded from the unified configuration layer."""

    exclude_patterns: tuple[str, ...] = (
        "__pycache__",
        ".git",
        ".pytest_cache",
        "test_*",
    )
    duplicate_similarity_threshold: float = 0.8
    minimum_duplicates: int = 2
    high_complexity_threshold: int = 10
    body_similarity_weight: float = 0.75
    signature_similarity_weight: float = 0.2
    complexity_similarity_weight: float = 0.05

    def __post_init__(self) -> None:
        patterns = self._validate_patterns(self.exclude_patterns)
        object.__setattr__(self, "exclude_patterns", patterns)

        threshold = float(self.duplicate_similarity_threshold)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                "module_registry.duplicate_similarity_threshold 必须位于 [0, 1]"
            )
        object.__setattr__(self, "duplicate_similarity_threshold", threshold)

        minimum = int(self.minimum_duplicates)
        if minimum < 2:
            raise ValueError("module_registry.minimum_duplicates 必须大于等于 2")
        object.__setattr__(self, "minimum_duplicates", minimum)

        high_complexity = int(self.high_complexity_threshold)
        if high_complexity < 1:
            raise ValueError("module_registry.high_complexity_threshold 必须大于等于 1")
        object.__setattr__(self, "high_complexity_threshold", high_complexity)

        weights = (
            float(self.body_similarity_weight),
            float(self.signature_similarity_weight),
            float(self.complexity_similarity_weight),
        )
        if any(weight < 0.0 for weight in weights) or sum(weights) <= 0.0:
            raise ValueError("module_registry 相似度权重必须为非负数且总和大于 0")
        object.__setattr__(self, "body_similarity_weight", weights[0])
        object.__setattr__(self, "signature_similarity_weight", weights[1])
        object.__setattr__(self, "complexity_similarity_weight", weights[2])

    @classmethod
    def from_config(cls, config: Any = None) -> "ModuleRegistrySettings":
        """Build settings from a mapping or the project's unified config manager."""
        if config is None:
            from yolov8.utils.common.env_config import get_config_manager

            config = get_config_manager()

        section = cls._get_section(config)
        defaults = cls()
        return cls(
            exclude_patterns=section.get("exclude_patterns", defaults.exclude_patterns),
            duplicate_similarity_threshold=section.get(
                "duplicate_similarity_threshold",
                defaults.duplicate_similarity_threshold,
            ),
            minimum_duplicates=section.get(
                "minimum_duplicates",
                defaults.minimum_duplicates,
            ),
            high_complexity_threshold=section.get(
                "high_complexity_threshold",
                defaults.high_complexity_threshold,
            ),
            body_similarity_weight=section.get(
                "body_similarity_weight",
                defaults.body_similarity_weight,
            ),
            signature_similarity_weight=section.get(
                "signature_similarity_weight",
                defaults.signature_similarity_weight,
            ),
            complexity_similarity_weight=section.get(
                "complexity_similarity_weight",
                defaults.complexity_similarity_weight,
            ),
        )

    @staticmethod
    def _get_section(config: Any) -> Mapping[str, Any]:
        if isinstance(config, Mapping):
            value = config.get("module_registry", {})
        elif hasattr(config, "get"):
            value = config.get("module_registry", {})
        else:
            raise TypeError("module_registry 配置必须是映射或提供 get() 方法")
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise TypeError("module_registry 配置节必须是映射")
        return value

    @staticmethod
    def _validate_patterns(patterns: Sequence[str]) -> tuple[str, ...]:
        if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence):
            raise TypeError("module_registry.exclude_patterns 必须是字符串序列")
        normalized = tuple(str(pattern).strip() for pattern in patterns)
        if any(not pattern for pattern in normalized):
            raise ValueError("module_registry.exclude_patterns 不允许空模式")
        return normalized


__all__ = [
    "ConsolidationSuggestion",
    "DuplicationReport",
    "FunctionInfo",
    "ModuleInfo",
    "ModuleRegistrySettings",
    "ModuleScanError",
]
