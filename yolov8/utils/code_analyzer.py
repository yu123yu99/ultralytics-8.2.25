"""Deterministic, evidence-based Python codebase analysis."""

from __future__ import annotations

import copy
import logging
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

from yolov8.utils.code_analyzer_config import CodeAnalyzerSettings
from yolov8.utils.code_analyzer_scan import (
    FileAnalysis,
    analyze_source_file,
    classify_module,
    is_test_file,
)
from yolov8.utils.common.repo_hygiene import (
    is_runtime_noise_path,
    iter_runtime_python_files,
    resolve_project_root,
)


_STATISTIC_NAMES = (
    "total_analyses",
    "successful_analyses",
    "failed_analyses",
    "total_files_analyzed",
)


def _empty_results() -> dict[str, Any]:
    return {
        "structure": {},
        "quality": {},
        "consistency": {},
        "completeness": {},
        "issues": [],
        "recommendations": [],
    }


class CodeAnalyzer:
    """Analyze Python structure and delivery completeness from AST evidence."""

    def __init__(
        self,
        root_dir: str | Path | None = None,
        logger: logging.Logger | None = None,
        config: Any = None,
        *,
        settings: CodeAnalyzerSettings | None = None,
    ) -> None:
        self.settings = settings or CodeAnalyzerSettings.from_config(config)
        selected_root = self.settings.default_root if root_dir is None else root_dir
        if not isinstance(selected_root, (str, Path)) or not str(selected_root).strip():
            raise ValueError("root_dir must be a non-empty path")
        self.root_dir = Path(selected_root).expanduser().resolve()
        if not self.root_dir.exists():
            raise FileNotFoundError(f"Code analysis root does not exist: {self.root_dir}")
        if not self.root_dir.is_dir():
            raise NotADirectoryError(
                f"Code analysis root must be a directory: {self.root_dir}"
            )

        self.project_root = resolve_project_root(self.root_dir).resolve()
        self.logger = logging.getLogger(__name__) if logger is None else logger
        self.analysis_results = _empty_results()
        self._file_analyses: tuple[FileAnalysis, ...] = ()
        self._analyzed = False
        self._lock = threading.RLock()
        self._statistics = dict.fromkeys(_STATISTIC_NAMES, 0)
        self._last_analysis_duration_seconds = 0.0

    def analyze(self) -> dict[str, Any]:
        """Execute one fresh scan and return an isolated result snapshot."""
        with self._lock:
            self._statistics["total_analyses"] += 1
            started_at = time.perf_counter()
            self.logger.info("开始代码库分析: %s", self.root_dir)
            try:
                self._file_analyses = self._scan_files()
                self.analysis_results = {
                    "structure": self._analyze_structure(),
                    "quality": self._analyze_quality(),
                    "consistency": self._analyze_consistency(),
                    "completeness": self._analyze_completeness(),
                    "issues": self._identify_issues(),
                    "recommendations": [],
                }
                self.analysis_results["recommendations"] = (
                    self._generate_recommendations()
                )
            except Exception:
                self._statistics["failed_analyses"] += 1
                self._last_analysis_duration_seconds = (
                    time.perf_counter() - started_at
                )
                raise

            self._analyzed = True
            self._statistics["successful_analyses"] += 1
            self._statistics["total_files_analyzed"] += self.analysis_results[
                "structure"
            ]["parsed_files"]
            self._last_analysis_duration_seconds = time.perf_counter() - started_at
            return copy.deepcopy(self.analysis_results)

    def _scan_files(self) -> tuple[FileAnalysis, ...]:
        if self.settings.include_test_files:
            candidates = [
                path
                for path in self.root_dir.rglob("*.py")
                if (
                    not is_runtime_noise_path(path)
                    or is_test_file(path, self.root_dir)
                )
                and "__pycache__" not in {
                    part.lower() for part in path.parts
                }
            ]
        else:
            candidates = list(iter_runtime_python_files(self.root_dir))
            candidates = [
                path
                for path in candidates
                if not is_test_file(path, self.root_dir)
            ]
        candidates.sort(key=lambda path: path.as_posix().lower())
        return tuple(
            analyze_source_file(
                path,
                self.root_dir,
                max_source_file_bytes=self.settings.max_source_file_bytes,
            )
            for path in candidates
        )

    def _analyze_structure(self) -> dict[str, Any]:
        module_counts = Counter(item.module_type for item in self._file_analyses)
        class_counts: Counter[str] = Counter()
        function_counts: Counter[str] = Counter()
        import_counts: Counter[str] = Counter()
        for item in self._file_analyses:
            class_counts[item.module_type] += item.class_count
            function_counts[item.module_type] += item.function_count
            import_counts[item.module_type] += item.import_count
        return {
            "total_files": len(self._file_analyses),
            "parsed_files": sum(item.parsed for item in self._file_analyses),
            "failed_files": sum(not item.parsed for item in self._file_analyses),
            "total_lines": sum(item.line_count for item in self._file_analyses),
            "modules": dict(sorted(module_counts.items())),
            "classes": dict(sorted(class_counts.items())),
            "functions": dict(sorted(function_counts.items())),
            "imports": dict(sorted(import_counts.items())),
        }

    def _get_module_type(self, file_path: Path) -> str:
        """Return the module category relative to the configured scan root."""
        return classify_module(Path(file_path), self.root_dir)

    def _analyze_quality(self) -> dict[str, int]:
        parsed = tuple(item for item in self._file_analyses if item.parsed)
        return {
            "analyzed_files": len(parsed),
            "error_handling": sum(item.error_handling for item in parsed),
            "logging_usage": sum(item.logging_usage for item in parsed),
            "docstrings": sum(item.docstrings for item in parsed),
            "type_hints": sum(item.type_hints for item in parsed),
            "context_managers": sum(item.context_managers for item in parsed),
            "statistics_tracking": sum(
                item.statistics_tracking for item in parsed
            ),
        }

    def _analyze_consistency(self) -> dict[str, int]:
        parsed = tuple(item for item in self._file_analyses if item.parsed)
        return {
            "analyzed_files": len(parsed),
            "config_usage": sum(item.config_usage for item in parsed),
            "logger_usage": sum(item.logger_usage for item in parsed),
            "error_handler_usage": sum(
                item.error_handler_usage for item in parsed
            ),
            "common_init_usage": sum(item.common_init_usage for item in parsed),
            "create_pattern": sum(item.create_pattern for item in parsed),
        }

    def _analyze_completeness(self) -> dict[str, Any]:
        test_directory = self.project_root / "tests"
        test_files = (
            sorted(test_directory.rglob("test_*.py"))
            if test_directory.is_dir()
            else []
        )
        requirements = sorted(self.project_root.glob("requirements*.txt"))
        readmes = sorted(self.project_root.glob("README*.md"))
        readmes.extend(sorted(self.project_root.glob("readme*.md")))
        readmes.extend(sorted(self.project_root.glob("使用说明*.md")))
        test_file_count = len(set(test_files))
        return {
            "has_tests": bool(test_files),
            "has_docs": (self.project_root / "docs").is_dir(),
            "has_requirements": bool(requirements),
            "has_config": (self.project_root / "config.yaml").is_file(),
            "has_readme": bool(set(readmes)),
            "has_pyproject": (self.project_root / "pyproject.toml").is_file(),
            "test_file_count": test_file_count,
            "test_coverage": test_file_count,
        }

    def _identify_issues(self) -> list[dict[str, Any]]:
        issues = [
            copy.deepcopy(item.issue)
            for item in self._file_analyses
            if item.issue is not None
        ]
        if not self._file_analyses:
            issues.append(
                {
                    "type": "empty_source_tree",
                    "file": str(self.root_dir),
                    "severity": "high",
                    "description": "扫描目录中没有可分析的 Python 源码",
                }
            )
        return issues

    def _generate_recommendations(self) -> list[str]:
        recommendations: list[str] = []
        structure = self.analysis_results["structure"]
        quality = self.analysis_results["quality"]
        consistency = self.analysis_results["consistency"]
        completeness = self.analysis_results["completeness"]
        parsed_files = structure["parsed_files"]

        if completeness["test_file_count"] < self.settings.minimum_test_files:
            recommendations.append(
                "增加测试文件，当前 "
                f"{completeness['test_file_count']} 个，目标至少 "
                f"{self.settings.minimum_test_files} 个"
            )
        if (
            parsed_files
            and quality["type_hints"] / parsed_files
            < self.settings.type_hint_target_ratio
        ):
            recommendations.append("增加类型提示覆盖，提高静态检查与接口可读性")
        if (
            parsed_files
            and consistency["config_usage"] / parsed_files
            < self.settings.config_usage_target_ratio
        ):
            recommendations.append("增加统一配置层使用，减少业务参数硬编码")
        if consistency["common_init_usage"]:
            recommendations.append(
                f"迁移 {consistency['common_init_usage']} 个仍使用 "
                "common_init 的模块到显式配置与依赖注入"
            )
        if structure["failed_files"]:
            recommendations.append(
                f"修复 {structure['failed_files']} 个无法完成 AST 分析的源码文件"
            )
        missing_artifacts = [
            label
            for key, label in (
                ("has_tests", "测试"),
                ("has_docs", "文档目录"),
                ("has_requirements", "依赖清单"),
                ("has_config", "配置文件"),
                ("has_readme", "README"),
                ("has_pyproject", "项目元数据"),
            )
            if not completeness[key]
        ]
        if missing_artifacts:
            recommendations.append(
                "补齐项目交付物: " + "、".join(missing_artifacts)
            )
        if not recommendations:
            recommendations.append("当前扫描范围未发现结构性改进项")
        return recommendations

    def generate_report(self) -> str:
        """Render a human-readable report, analyzing first when necessary."""
        with self._lock:
            if not self._analyzed:
                self.analyze()
            results = copy.deepcopy(self.analysis_results)

        structure = results["structure"]
        quality = results["quality"]
        consistency = results["consistency"]
        completeness = results["completeness"]
        total_files = structure["total_files"]
        parsed_files = structure["parsed_files"]

        report = [
            "=" * 80,
            "代码库分析报告",
            "=" * 80,
            "",
            "## 1. 代码结构分析",
            f"总文件数: {total_files}",
            f"成功解析: {parsed_files}",
            f"解析失败: {structure['failed_files']}",
            f"总代码行数: {structure['total_lines']}",
            "模块分布:",
        ]
        report.extend(
            f"  - {module_type}: {count} 个文件"
            for module_type, count in structure["modules"].items()
        )
        report.extend(["", "## 2. 代码质量分析"])
        if parsed_files:
            report.extend(
                [
                    f"错误处理覆盖率: {quality['error_handling'] / parsed_files * 100:.1f}%",
                    f"日志使用覆盖率: {quality['logging_usage'] / parsed_files * 100:.1f}%",
                    f"文档字符串覆盖率: {quality['docstrings'] / parsed_files * 100:.1f}%",
                    f"类型提示覆盖率: {quality['type_hints'] / parsed_files * 100:.1f}%",
                    f"上下文管理器支持: {quality['context_managers']} 个模块",
                    f"统计跟踪支持: {quality['statistics_tracking']} 个模块",
                ]
            )

        report.extend(["", "## 3. 代码一致性分析"])
        if parsed_files:
            report.extend(
                [
                    f"配置管理使用率: {consistency['config_usage'] / parsed_files * 100:.1f}%",
                    f"日志系统使用率: {consistency['logger_usage'] / parsed_files * 100:.1f}%",
                    f"错误处理使用率: {consistency['error_handler_usage'] / parsed_files * 100:.1f}%",
                    f"旧初始化使用率: {consistency['common_init_usage'] / parsed_files * 100:.1f}%",
                ]
            )

        report.extend(
            [
                "",
                "## 4. 代码完整性分析",
                f"测试框架: {'YES' if completeness['has_tests'] else 'NO'}",
                f"测试文件数: {completeness['test_file_count']}",
                f"文档目录: {'YES' if completeness['has_docs'] else 'NO'}",
                f"依赖文件: {'YES' if completeness['has_requirements'] else 'NO'}",
                f"配置文件: {'YES' if completeness['has_config'] else 'NO'}",
                f"说明文档: {'YES' if completeness['has_readme'] else 'NO'}",
                f"项目元数据: {'YES' if completeness['has_pyproject'] else 'NO'}",
                "",
            ]
        )
        if results["issues"]:
            report.append("## 5. 发现的问题")
            for issue in results["issues"]:
                location = issue["file"]
                if "line" in issue:
                    location += f":{issue['line']}"
                report.append(
                    f"  - [{issue['severity']}] {location} - "
                    f"{issue['description']}"
                )
            report.append("")
        report.append("## 6. 改进建议")
        report.extend(
            f"  {index}. {recommendation}"
            for index, recommendation in enumerate(
                results["recommendations"], 1
            )
        )
        report.append("")
        report.append("=" * 80)
        return "\n".join(report)

    def get_statistics(self) -> dict[str, int | float]:
        with self._lock:
            statistics = dict(self._statistics)
            statistics["last_analysis_duration_seconds"] = (
                self._last_analysis_duration_seconds
            )
        statistics["analysis_success_rate"] = (
            statistics["successful_analyses"] / statistics["total_analyses"]
            if statistics["total_analyses"]
            else 0.0
        )
        return statistics

    def reset_statistics(self) -> None:
        with self._lock:
            self._statistics = dict.fromkeys(_STATISTIC_NAMES, 0)
            self._last_analysis_duration_seconds = 0.0


def analyze_codebase(
    root_dir: str | Path | None = None,
    logger: logging.Logger | None = None,
    config: Any = None,
    *,
    settings: CodeAnalyzerSettings | None = None,
) -> dict[str, Any]:
    """Analyze a codebase through the compatibility facade."""
    return CodeAnalyzer(
        root_dir,
        logger,
        config,
        settings=settings,
    ).analyze()


def generate_analysis_report(
    root_dir: str | Path | None = None,
    logger: logging.Logger | None = None,
    config: Any = None,
    *,
    settings: CodeAnalyzerSettings | None = None,
) -> str:
    """Analyze a codebase and render its text report."""
    return CodeAnalyzer(
        root_dir,
        logger,
        config,
        settings=settings,
    ).generate_report()


__all__ = [
    "CodeAnalyzer",
    "analyze_codebase",
    "generate_analysis_report",
]
