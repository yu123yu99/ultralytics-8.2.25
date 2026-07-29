"""Duplicate-function analysis and consolidation planning."""

from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher
from typing import Any

from yolov8.utils.model.module_registry_types import (
    ConsolidationSuggestion,
    DuplicationReport,
    FunctionInfo,
    ModuleInfo,
    ModuleRegistrySettings,
)


class ModuleDuplicationAnalyzerMixin:
    """Analyze duplicate functions over scanner-owned registry state."""

    settings: ModuleRegistrySettings
    modules: dict[str, ModuleInfo]
    function_map: dict[str, list[str]]
    dependency_graph: dict[str, set[str]]
    reverse_dependency_graph: dict[str, set[str]]
    _lock: Any

    def find_duplicate_functions(
        self,
        similarity_threshold: float | None = None,
    ) -> list[DuplicationReport]:
        threshold = (
            self.settings.duplicate_similarity_threshold
            if similarity_threshold is None
            else float(similarity_threshold)
        )
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("similarity_threshold 必须位于 [0, 1]")

        with self._lock:
            duplicates: list[DuplicationReport] = []
            for function_name in sorted(self.function_map):
                module_names = sorted(set(self.function_map[function_name]))
                if len(module_names) <= 1:
                    continue
                functions: list[tuple[str, FunctionInfo]] = []
                for module_name in module_names:
                    module = self.modules.get(module_name)
                    if module is None:
                        continue
                    functions.extend(
                        (module_name, function)
                        for function in module.functions
                        if function.name == function_name
                    )
                pair_scores = self._calculate_module_pair_similarities(functions)
                for duplicate_modules in self._similarity_components(
                    module_names,
                    pair_scores,
                    threshold,
                ):
                    relevant_scores = [
                        score
                        for (module1, module2), score in pair_scores.items()
                        if module1 in duplicate_modules
                        and module2 in duplicate_modules
                        and score >= threshold
                    ]
                    max_similarity = max(relevant_scores, default=0.0)
                    impact = self._analyze_duplication_impact(
                        duplicate_modules,
                        function_name,
                    )
                    duplicates.append(
                        DuplicationReport(
                            function_name,
                            duplicate_modules,
                            max_similarity,
                            self._generate_duplication_recommendation(
                                function_name,
                                duplicate_modules,
                                max_similarity,
                                impact,
                            ),
                            impact,
                        )
                    )
            return duplicates

    def _calculate_function_similarity(
        self,
        functions: list[tuple[str, FunctionInfo]],
    ) -> dict[str, float]:
        pair_scores = self._calculate_module_pair_similarities(functions)
        function_name = functions[0][1].name if functions else ""
        return {
            f"{module1}:{function_name} <-> {module2}:{function_name}": score
            for (module1, module2), score in pair_scores.items()
        }

    def _calculate_module_pair_similarities(
        self,
        functions: list[tuple[str, FunctionInfo]],
    ) -> dict[tuple[str, str], float]:
        pair_scores: dict[tuple[str, str], float] = {}
        for index, (module1, func1) in enumerate(functions):
            for module2, func2 in functions[index + 1 :]:
                if module1 == module2:
                    continue
                pair = tuple(sorted((module1, module2)))
                score = self._function_similarity(func1, func2)
                pair_scores[pair] = max(pair_scores.get(pair, 0.0), score)
        return pair_scores

    def _function_similarity(
        self,
        func1: FunctionInfo,
        func2: FunctionInfo,
    ) -> float:
        weights = (
            self.settings.body_similarity_weight,
            self.settings.signature_similarity_weight,
            self.settings.complexity_similarity_weight,
        )
        total_weight = sum(weights)
        if func1.hash_value and func1.hash_value == func2.hash_value:
            return 1.0
        body_similarity = (
            SequenceMatcher(
                None,
                func1.normalized_source,
                func2.normalized_source,
                autojunk=False,
            ).ratio()
            if func1.normalized_source and func2.normalized_source
            else 0.0
        )
        signature_similarity = SequenceMatcher(
            None,
            func1.signature,
            func2.signature,
            autojunk=False,
        ).ratio()
        complexity_similarity = 1.0 - abs(func1.complexity - func2.complexity) / max(
            func1.complexity, func2.complexity, 1
        )
        similarity = (
            body_similarity * weights[0]
            + signature_similarity * weights[1]
            + complexity_similarity * weights[2]
        ) / total_weight
        return round(similarity, 6)

    @staticmethod
    def _similarity_components(
        module_names: list[str],
        pair_scores: dict[tuple[str, str], float],
        threshold: float,
    ) -> list[list[str]]:
        adjacency: dict[str, set[str]] = defaultdict(set)
        for (module1, module2), score in pair_scores.items():
            if score >= threshold:
                adjacency[module1].add(module2)
                adjacency[module2].add(module1)

        components: list[list[str]] = []
        visited: set[str] = set()
        for module_name in sorted(set(module_names)):
            if module_name in visited or module_name not in adjacency:
                continue
            pending = [module_name]
            component: set[str] = set()
            while pending:
                current = pending.pop()
                if current in component:
                    continue
                component.add(current)
                pending.extend(adjacency[current] - component)
            visited.update(component)
            if len(component) > 1:
                components.append(sorted(component))
        return components

    def _analyze_duplication_impact(
        self,
        module_names: list[str],
        func_name: str,
    ) -> dict[str, Any]:
        total_usage = sum(
            self.modules[name].usage_count
            for name in module_names
            if name in self.modules
        )
        dependent_modules: set[str] = set()
        duplicate_lines = 0
        for module_name in module_names:
            dependent_modules.update(
                self.reverse_dependency_graph.get(module_name, set())
            )
            module = self.modules.get(module_name)
            if module is not None:
                duplicate_lines += sum(
                    function.lines_of_code
                    for function in module.functions
                    if function.name == func_name
                )

        dependent_count = len(dependent_modules)
        return {
            "total_usage": total_usage,
            "dependent_modules": sorted(dependent_modules),
            "consolidation_complexity": dependent_count,
            "duplicate_lines": duplicate_lines,
            "maintenance_cost": (
                "HIGH"
                if dependent_count > 5
                else "MEDIUM"
                if dependent_count > 2
                else "LOW"
            ),
        }

    @staticmethod
    def _generate_duplication_recommendation(
        func_name: str,
        module_names: list[str],
        similarity: float,
        impact: dict[str, Any],
    ) -> str:
        del func_name, module_names, impact
        if similarity >= 0.95:
            return (
                "CONSOLIDATE: Functions are nearly identical. "
                "Move to shared utility module."
            )
        if similarity >= 0.8:
            return (
                "REVIEW: Functions are very similar. "
                "Consider consolidation or refactoring."
            )
        return (
            "MONITOR: Functions have the same name but different implementations. "
            "Consider renaming."
        )

    def suggest_consolidation(
        self,
        min_duplicates: int | None = None,
    ) -> list[ConsolidationSuggestion]:
        minimum = (
            self.settings.minimum_duplicates
            if min_duplicates is None
            else int(min_duplicates)
        )
        if minimum < 2:
            raise ValueError("min_duplicates 必须大于等于 2")

        with self._lock:
            grouped: dict[str, list[DuplicationReport]] = defaultdict(list)
            for duplicate in self.find_duplicate_functions():
                if len(duplicate.modules) < minimum:
                    continue
                target = self._select_consolidation_target(duplicate.modules)
                grouped[target].append(duplicate)

            suggestions: list[ConsolidationSuggestion] = []
            for target in sorted(grouped):
                reports = grouped[target]
                source_modules = sorted(
                    {
                        module
                        for report in reports
                        for module in report.modules
                        if module != target
                    }
                )
                functions = sorted({report.function_name for report in reports})
                if not source_modules:
                    continue
                effort, risk = self._assess_consolidation_effort(
                    target,
                    source_modules,
                    functions,
                )
                benefits, issues = self._analyze_consolidation_benefits_risks(
                    target,
                    source_modules,
                    functions,
                )
                suggestions.append(
                    ConsolidationSuggestion(
                        target_module=target,
                        source_modules=source_modules,
                        functions_to_move=functions,
                        estimated_effort=effort,
                        risk_level=risk,
                        benefits=benefits,
                        potential_issues=issues,
                    )
                )
            return suggestions

    def _select_consolidation_target(self, module_names: list[str]) -> str:
        def target_key(name: str) -> tuple[int, int, str]:
            module = self.modules.get(name)
            return (
                -(module.usage_count if module is not None else 0),
                -len(self.reverse_dependency_graph.get(name, set())),
                name,
            )

        return sorted(set(module_names), key=target_key)[0]

    def _assess_consolidation_effort(
        self,
        target_module: str,
        source_modules: list[str],
        functions: list[str],
    ) -> tuple[str, str]:
        total_dependencies = len(
            self.reverse_dependency_graph.get(target_module, set())
        ) + sum(
            len(self.reverse_dependency_graph.get(module, set()))
            for module in source_modules
        )
        function_count = len(functions)
        if function_count <= 3 and total_dependencies <= 5:
            effort = "LOW"
        elif function_count <= 8 and total_dependencies <= 15:
            effort = "MEDIUM"
        else:
            effort = "HIGH"

        if total_dependencies <= 3:
            risk = "LOW"
        elif total_dependencies <= 10:
            risk = "MEDIUM"
        else:
            risk = "HIGH"
        return effort, risk

    def _analyze_consolidation_benefits_risks(
        self,
        target_module: str,
        source_modules: list[str],
        functions: list[str],
    ) -> tuple[list[str], list[str]]:
        benefits = [
            f"Eliminate {len(functions)} duplicate functions",
            "Reduce maintenance overhead",
            "Improve code consistency",
            "Centralize related functionality",
        ]
        issues: list[str] = []
        total_deps = sum(
            len(self.reverse_dependency_graph.get(module, set()))
            for module in source_modules
        )
        if total_deps > 10:
            issues.append(f"High number of dependent modules ({total_deps})")
        if len(source_modules) > 5:
            issues.append(f"Many source modules involved ({len(source_modules)})")
        if self._has_circular_dependency_risk(target_module, source_modules):
            issues.append("Potential circular dependency risk")
        return benefits, issues

    def _has_circular_dependency_risk(
        self,
        target_module: str,
        source_modules: list[str],
    ) -> bool:
        return any(
            self._has_dependency_path(target_module, source)
            or self._has_dependency_path(source, target_module)
            for source in source_modules
        )

    def _has_dependency_path(self, start: str, target: str) -> bool:
        pending = [start]
        visited: set[str] = set()
        while pending:
            current = pending.pop()
            if current in visited:
                continue
            visited.add(current)
            for dependency in self.dependency_graph.get(current, set()):
                if dependency == target:
                    return True
                if dependency not in visited:
                    pending.append(dependency)
        return False


__all__ = ["ModuleDuplicationAnalyzerMixin"]
