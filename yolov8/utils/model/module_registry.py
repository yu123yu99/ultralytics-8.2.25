"""
模块注册和管理系统
提供模块扫描、重复检测、依赖分析和整合建议功能
"""

import ast
import importlib
import inspect
import sys
from pathlib import Path
from typing import Dict, List, Set, Optional, Any, Tuple, Union
from dataclasses import dataclass, field
from collections import defaultdict
import hashlib
import json
from datetime import datetime

from yolov8.utils.common.repo_hygiene import is_runtime_noise_path
from yolov8.utils.common.standardized_logger import get_logger

logger = get_logger(__name__)


@dataclass
class FunctionInfo:
    """函数信息"""

    name: str
    signature: str
    docstring: Optional[str]
    line_number: int
    complexity: int = 0
    hash_value: str = ""


@dataclass
class ModuleInfo:
    """模块信息"""

    name: str
    path: str
    functions: List[FunctionInfo] = field(default_factory=list)
    classes: List[str] = field(default_factory=list)
    dependencies: Set[str] = field(default_factory=set)
    imports: Set[str] = field(default_factory=set)
    description: str = ""
    usage_count: int = 0
    last_modified: Optional[datetime] = None
    file_size: int = 0
    lines_of_code: int = 0

    def __post_init__(self):
        if self.last_modified is None:
            try:
                self.last_modified = datetime.fromtimestamp(Path(self.path).stat().st_mtime)
                self.file_size = Path(self.path).stat().st_size
            except (OSError, FileNotFoundError):
                self.last_modified = datetime.now()
                self.file_size = 0


@dataclass
class DuplicationReport:
    """重复报告"""

    function_name: str
    modules: List[str]
    similarity_score: float
    recommendation: str
    impact_analysis: Dict[str, Any]


@dataclass
class ConsolidationSuggestion:
    """整合建议"""

    target_module: str
    source_modules: List[str]
    functions_to_move: List[str]
    estimated_effort: str  # LOW, MEDIUM, HIGH
    risk_level: str  # LOW, MEDIUM, HIGH
    benefits: List[str]
    potential_issues: List[str]


class ModuleAnalyzer:
    """模块分析器"""

    def __init__(self):
        self.ast_cache: Dict[str, ast.AST] = {}

    def analyze_file(self, file_path: str) -> Tuple[List[FunctionInfo], List[str], Set[str], Set[str], int]:
        """分析Python文件"""
        try:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
            except UnicodeDecodeError:
                # 兼容 Windows 下非 UTF-8 编码的临时文件（测试写入未指定编码）
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()

            # 解析AST
            tree = ast.parse(content)
            self.ast_cache[file_path] = tree

            functions = []
            classes = []
            dependencies = set()
            imports = set()
            lines_of_code = len(
                [line for line in content.split("\n") if line.strip() and not line.strip().startswith("#")]
            )

            # 遍历AST节点
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    func_info = self._analyze_function(node, content)
                    functions.append(func_info)

                elif isinstance(node, ast.ClassDef):
                    classes.append(node.name)

                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        imports.add(alias.name)
                        dependencies.add(alias.name.split(".")[0])

                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        imports.add(node.module)
                        dependencies.add(node.module.split(".")[0])

            return functions, classes, dependencies, imports, lines_of_code

        except Exception as e:
            logger.error(f"Failed to analyze file {file_path}: {e}")
            return [], [], set(), set(), 0

    def _analyze_function(self, node: ast.FunctionDef, content: str) -> FunctionInfo:
        """分析函数"""
        # 获取函数签名
        signature = self._get_function_signature(node)

        # 获取文档字符串
        docstring = ast.get_docstring(node)

        # 计算复杂度（简单的圈复杂度）
        complexity = self._calculate_complexity(node)

        # 计算函数内容哈希
        func_content = ast.get_source_segment(content, node) or ""
        hash_value = hashlib.md5(func_content.encode()).hexdigest()

        return FunctionInfo(
            name=node.name,
            signature=signature,
            docstring=docstring,
            line_number=node.lineno,
            complexity=complexity,
            hash_value=hash_value,
        )

    def _get_function_signature(self, node: ast.FunctionDef) -> str:
        """获取函数签名"""
        args = []

        # 处理普通参数
        for arg in node.args.args:
            args.append(arg.arg)

        # 处理默认参数
        defaults_offset = len(node.args.args) - len(node.args.defaults)
        for i, default in enumerate(node.args.defaults):
            arg_index = defaults_offset + i
            if arg_index < len(args):
                args[arg_index] += f"={ast.unparse(default)}"

        # 处理*args
        if node.args.vararg:
            args.append(f"*{node.args.vararg.arg}")

        # 处理**kwargs
        if node.args.kwarg:
            args.append(f"**{node.args.kwarg.arg}")

        return f"{node.name}({', '.join(args)})"

    def _calculate_complexity(self, node: ast.FunctionDef) -> int:
        """计算圈复杂度"""
        complexity = 1  # 基础复杂度

        for child in ast.walk(node):
            if isinstance(child, (ast.If, ast.While, ast.For, ast.AsyncFor)):
                complexity += 1
            elif isinstance(child, ast.ExceptHandler):
                complexity += 1
            elif isinstance(child, ast.BoolOp):
                complexity += len(child.values) - 1

        return complexity


class ModuleRegistry:
    """模块注册中心"""

    def __init__(self):
        self.modules: Dict[str, ModuleInfo] = {}
        self.function_map: Dict[str, List[str]] = defaultdict(list)  # function_name -> [module_names]
        self.dependency_graph: Dict[str, Set[str]] = {}
        self.reverse_dependency_graph: Dict[str, Set[str]] = defaultdict(set)
        self.analyzer = ModuleAnalyzer()
        self._scan_cache: Dict[str, float] = {}  # path -> last_modified_time

    def scan_modules(
        self,
        base_paths: Union[str, List[str]],
        exclude_patterns: Optional[List[str]] = None,
        force_rescan: bool = False,
    ) -> Dict[str, ModuleInfo]:
        """扫描模块"""
        if isinstance(base_paths, str):
            base_paths = [base_paths]

        exclude_patterns = exclude_patterns or ["__pycache__", ".git", ".pytest_cache", "test_*"]

        scanned_modules = {}

        for base_path in base_paths:
            base_path = Path(base_path)
            if not base_path.exists():
                logger.warning(f"Base path does not exist: {base_path}")
                continue

            logger.info(f"Scanning modules in: {base_path}")

            # 递归扫描Python文件
            for py_file in base_path.rglob("*.py"):
                if is_runtime_noise_path(py_file):
                    continue

                # 检查排除模式
                if any(pattern in str(py_file) for pattern in exclude_patterns):
                    continue

                if py_file.name.startswith("__") and py_file.name != "__init__.py":
                    continue

                # 检查是否需要重新扫描
                if not force_rescan and self._should_skip_scan(py_file):
                    continue

                module_name = self._get_module_name(py_file, base_path)

                try:
                    module_info = self._scan_single_module(module_name, str(py_file))
                    if module_info:
                        scanned_modules[module_name] = module_info
                        self.modules[module_name] = module_info

                        # ✅ 性能优化：批量更新函数映射，减少循环开销
                        function_names = [func.name for func in module_info.functions]
                        for func_name in function_names:
                            self.function_map[func_name].append(module_name)

                        # 更新依赖图
                        self.dependency_graph[module_name] = module_info.dependencies

                        # ✅ 性能优化：使用集合操作优化反向依赖图更新
                        dependencies_set = set(module_info.dependencies)
                        for dep in dependencies_set:
                            self.reverse_dependency_graph[dep].add(module_name)

                        logger.debug(f"Scanned module: {module_name}")

                except Exception as e:
                    logger.error(f"Failed to scan module {py_file}: {e}")

        logger.info(f"Scanned {len(scanned_modules)} modules")
        return scanned_modules

    def _should_skip_scan(self, py_file: Path) -> bool:
        """检查是否应该跳过扫描"""
        try:
            current_mtime = py_file.stat().st_mtime
            cached_mtime = self._scan_cache.get(str(py_file))

            if cached_mtime and current_mtime <= cached_mtime:
                return True

            self._scan_cache[str(py_file)] = current_mtime
            return False

        except OSError:
            return False

    def _get_module_name(self, py_file: Path, base_path: Path) -> str:
        """获取模块名称"""
        relative_path = py_file.relative_to(base_path)
        module_parts = list(relative_path.parts[:-1])  # 排除文件名

        if py_file.name != "__init__.py":
            module_parts.append(py_file.stem)

        return ".".join(module_parts) if module_parts else py_file.stem

    def _scan_single_module(self, module_name: str, file_path: str) -> Optional[ModuleInfo]:
        """扫描单个模块"""
        try:
            functions, classes, dependencies, imports, lines_of_code = self.analyzer.analyze_file(file_path)

            # 获取模块描述（从文档字符串）
            description = self._get_module_description(file_path)

            module_info = ModuleInfo(
                name=module_name,
                path=file_path,
                functions=functions,
                classes=classes,
                dependencies=dependencies,
                imports=imports,
                description=description,
                lines_of_code=lines_of_code,
            )

            return module_info

        except Exception as e:
            logger.error(f"Failed to scan module {module_name}: {e}")
            return None

    def _get_module_description(self, file_path: str) -> str:
        """获取模块描述"""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            tree = ast.parse(content)
            return ast.get_docstring(tree) or ""

        except Exception:
            return ""

    def find_duplicate_functions(self, similarity_threshold: float = 0.8) -> List[DuplicationReport]:
        """查找重复功能"""
        duplicates = []
        processed_functions = set()

        for func_name, module_names in self.function_map.items():
            if len(module_names) <= 1 or func_name in processed_functions:
                continue

            processed_functions.add(func_name)

            # 获取所有同名函数
            functions = []
            for module_name in module_names:
                module = self.modules.get(module_name)
                if module:
                    for func in module.functions:
                        if func.name == func_name:
                            functions.append((module_name, func))

            if len(functions) <= 1:
                continue

            # 计算相似度
            similarity_scores = self._calculate_function_similarity(functions)
            max_similarity = max(similarity_scores.values()) if similarity_scores else 0

            if max_similarity >= similarity_threshold:
                impact_analysis = self._analyze_duplication_impact(module_names, func_name)

                recommendation = self._generate_duplication_recommendation(
                    func_name, module_names, max_similarity, impact_analysis
                )

                duplicates.append(
                    DuplicationReport(
                        function_name=func_name,
                        modules=module_names,
                        similarity_score=max_similarity,
                        recommendation=recommendation,
                        impact_analysis=impact_analysis,
                    )
                )

        return duplicates

    def _calculate_function_similarity(self, functions: List[Tuple[str, FunctionInfo]]) -> Dict[str, float]:
        """计算函数相似度"""
        similarities = {}

        for i, (module1, func1) in enumerate(functions):
            for j, (module2, func2) in enumerate(functions[i + 1 :], i + 1):
                # 基于哈希值的快速比较
                if func1.hash_value == func2.hash_value:
                    similarity = 1.0
                else:
                    # 基于签名和复杂度的相似度
                    sig_similarity = 1.0 if func1.signature == func2.signature else 0.5
                    complexity_similarity = 1.0 - abs(func1.complexity - func2.complexity) / max(
                        func1.complexity, func2.complexity, 1
                    )
                    similarity = (sig_similarity + complexity_similarity) / 2

                key = f"{module1}:{func1.name} <-> {module2}:{func2.name}"
                similarities[key] = similarity

        return similarities

    def _analyze_duplication_impact(self, module_names: List[str], func_name: str) -> Dict[str, Any]:
        """分析重复影响"""
        total_usage = sum(self.modules[mod].usage_count for mod in module_names if mod in self.modules)

        dependent_modules = set()
        for module_name in module_names:
            dependent_modules.update(self.reverse_dependency_graph.get(module_name, set()))

        # 计算代码重复度
        total_lines = sum(
            len([f for f in self.modules[mod].functions if f.name == func_name])
            for mod in module_names
            if mod in self.modules
        )

        return {
            "total_usage": total_usage,
            "dependent_modules": list(dependent_modules),
            "consolidation_complexity": len(dependent_modules),
            "duplicate_lines": total_lines,
            "maintenance_cost": (
                "HIGH" if len(dependent_modules) > 5 else "MEDIUM" if len(dependent_modules) > 2 else "LOW"
            ),
        }

    def _generate_duplication_recommendation(
        self, func_name: str, module_names: List[str], similarity: float, impact: Dict[str, Any]
    ) -> str:
        """生成重复处理建议"""
        if similarity >= 0.95:
            return f"CONSOLIDATE: Functions are nearly identical. Move to shared utility module."
        elif similarity >= 0.8:
            return f"REVIEW: Functions are very similar. Consider consolidation or refactoring."
        else:
            return f"MONITOR: Functions have same name but different implementations. Consider renaming."

    def suggest_consolidation(self, min_duplicates: int = 2) -> List[ConsolidationSuggestion]:
        """建议模块整合"""
        suggestions = []
        duplicates = self.find_duplicate_functions()

        # 按模块分组重复函数
        module_duplicates = defaultdict(list)
        for dup in duplicates:
            if len(dup.modules) >= min_duplicates:
                for module in dup.modules:
                    module_duplicates[module].append(dup)

        # 生成整合建议
        for target_module, dups in module_duplicates.items():
            if len(dups) < min_duplicates:
                continue

            source_modules = set()
            functions_to_move = []

            for dup in dups:
                functions_to_move.append(dup.function_name)
                source_modules.update(mod for mod in dup.modules if mod != target_module)

            if not source_modules:
                continue

            # 评估整合难度和风险
            effort, risk = self._assess_consolidation_effort(target_module, list(source_modules), functions_to_move)

            # 生成收益和风险分析
            benefits, issues = self._analyze_consolidation_benefits_risks(
                target_module, list(source_modules), functions_to_move
            )

            suggestions.append(
                ConsolidationSuggestion(
                    target_module=target_module,
                    source_modules=list(source_modules),
                    functions_to_move=functions_to_move,
                    estimated_effort=effort,
                    risk_level=risk,
                    benefits=benefits,
                    potential_issues=issues,
                )
            )

        return suggestions

    def _assess_consolidation_effort(
        self, target_module: str, source_modules: List[str], functions: List[str]
    ) -> Tuple[str, str]:
        """评估整合工作量和风险"""
        # 计算依赖复杂度
        total_dependencies = len(self.reverse_dependency_graph.get(target_module, set()))
        for module in source_modules:
            total_dependencies += len(self.reverse_dependency_graph.get(module, set()))

        # 计算函数数量
        function_count = len(functions)

        # 评估工作量
        if function_count <= 3 and total_dependencies <= 5:
            effort = "LOW"
        elif function_count <= 8 and total_dependencies <= 15:
            effort = "MEDIUM"
        else:
            effort = "HIGH"

        # 评估风险
        if total_dependencies <= 3:
            risk = "LOW"
        elif total_dependencies <= 10:
            risk = "MEDIUM"
        else:
            risk = "HIGH"

        return effort, risk

    def _analyze_consolidation_benefits_risks(
        self, target_module: str, source_modules: List[str], functions: List[str]
    ) -> Tuple[List[str], List[str]]:
        """分析整合收益和风险"""
        benefits = [
            f"Eliminate {len(functions)} duplicate functions",
            "Reduce maintenance overhead",
            "Improve code consistency",
            "Centralize related functionality",
        ]

        issues = []

        # 检查潜在问题
        total_deps = sum(len(self.reverse_dependency_graph.get(mod, set())) for mod in source_modules)
        if total_deps > 10:
            issues.append(f"High number of dependent modules ({total_deps})")

        if len(source_modules) > 5:
            issues.append(f"Many source modules involved ({len(source_modules)})")

        # 检查循环依赖风险
        if self._has_circular_dependency_risk(target_module, source_modules):
            issues.append("Potential circular dependency risk")

        return benefits, issues

    def _has_circular_dependency_risk(self, target_module: str, source_modules: List[str]) -> bool:
        """检查循环依赖风险"""
        target_deps = self.dependency_graph.get(target_module, set())

        for source_module in source_modules:
            if source_module in target_deps:
                return True

            # 检查间接依赖
            source_deps = self.dependency_graph.get(source_module, set())
            if target_module in source_deps:
                return True

        return False

    def get_module_stats(self) -> Dict[str, Any]:
        """获取模块统计信息"""
        total_modules = len(self.modules)
        total_functions = sum(len(mod.functions) for mod in self.modules.values())
        total_classes = sum(len(mod.classes) for mod in self.modules.values())
        total_lines = sum(mod.lines_of_code for mod in self.modules.values())

        # 重复函数统计
        duplicate_functions = len([name for name, modules in self.function_map.items() if len(modules) > 1])

        # 复杂度统计
        complexities = []
        for module in self.modules.values():
            for func in module.functions:
                complexities.append(func.complexity)

        avg_complexity = sum(complexities) / len(complexities) if complexities else 0

        return {
            "total_modules": total_modules,
            "total_functions": total_functions,
            "total_classes": total_classes,
            "total_lines_of_code": total_lines,
            "duplicate_functions": duplicate_functions,
            "average_complexity": round(avg_complexity, 2),
            "high_complexity_functions": len([c for c in complexities if c > 10]),
            "modules_with_no_docs": len([m for m in self.modules.values() if not m.description]),
        }

    def export_report(self, output_path: str):
        """导出分析报告"""
        report = {
            "timestamp": datetime.now().isoformat(),
            "stats": self.get_module_stats(),
            "modules": {
                name: {
                    "path": info.path,
                    "functions": len(info.functions),
                    "classes": len(info.classes),
                    "dependencies": list(info.dependencies),
                    "lines_of_code": info.lines_of_code,
                    "description": info.description,
                }
                for name, info in self.modules.items()
            },
            "duplicates": [
                {
                    "function": dup.function_name,
                    "modules": dup.modules,
                    "similarity": dup.similarity_score,
                    "recommendation": dup.recommendation,
                }
                for dup in self.find_duplicate_functions()
            ],
            "consolidation_suggestions": [
                {
                    "target_module": sug.target_module,
                    "source_modules": sug.source_modules,
                    "functions_to_move": sug.functions_to_move,
                    "effort": sug.estimated_effort,
                    "risk": sug.risk_level,
                    "benefits": sug.benefits,
                    "issues": sug.potential_issues,
                }
                for sug in self.suggest_consolidation()
            ],
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        logger.info(f"Module analysis report exported to: {output_path}")


# 示例使用
if __name__ == "__main__":
    registry = ModuleRegistry()

    # 扫描utils目录
    modules = registry.scan_modules("utils", exclude_patterns=["__pycache__", "test_*"])

    # 查找重复函数
    duplicates = registry.find_duplicate_functions()
    logger.info(f"Found {len(duplicates)} duplicate functions")

    # 获取整合建议
    suggestions = registry.suggest_consolidation()
    logger.info(f"Generated {len(suggestions)} consolidation suggestions")

    # 导出报告
    registry.export_report("module_analysis_report.json")
