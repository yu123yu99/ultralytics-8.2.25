#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
代码库分析工具
提供全面的代码质量、统一性和完整性分析
"""

import os
import ast
import logging
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
from collections import defaultdict

from yolov8.utils.common.repo_hygiene import iter_runtime_python_files, resolve_project_root


class CodeAnalyzer:
    """
    代码库分析器
    分析代码质量、统一性和完整性
    """

    def __init__(self, root_dir: str = "yolov8", logger: Optional[logging.Logger] = None):
        """
        初始化代码分析器

        Args:
            root_dir: 代码根目录
            logger: 日志记录器
        """
        self.root_dir = Path(root_dir)
        self.logger = logger or logging.getLogger(__name__)

        # 分析结果
        self.analysis_results = {
            "structure": {},
            "quality": {},
            "consistency": {},
            "completeness": {},
            "issues": [],
            "recommendations": [],
        }

    def analyze(self) -> Dict[str, Any]:
        """
        执行完整分析

        Returns:
            分析结果字典
        """
        self.logger.info("开始代码库分析...")

        # 1. 结构分析
        self.analysis_results["structure"] = self._analyze_structure()

        # 2. 质量分析
        self.analysis_results["quality"] = self._analyze_quality()

        # 3. 一致性分析
        self.analysis_results["consistency"] = self._analyze_consistency()

        # 4. 完整性分析
        self.analysis_results["completeness"] = self._analyze_completeness()

        # 5. 问题识别
        self.analysis_results["issues"] = self._identify_issues()

        # 6. 改进建议
        self.analysis_results["recommendations"] = self._generate_recommendations()

        return self.analysis_results

    def _analyze_structure(self) -> Dict[str, Any]:
        """分析代码结构"""
        structure = {
            "total_files": 0,
            "total_lines": 0,
            "modules": defaultdict(int),
            "classes": defaultdict(int),
            "functions": defaultdict(int),
            "imports": defaultdict(int),
        }

        for py_file in iter_runtime_python_files(self.root_dir):
            if "test" in str(py_file).lower():
                continue

            structure["total_files"] += 1

            try:
                with open(py_file, "r", encoding="utf-8") as f:
                    content = f.read()
                    structure["total_lines"] += len(content.splitlines())

                    # 解析AST
                    tree = ast.parse(content)

                    # 统计模块
                    module_type = self._get_module_type(py_file)
                    structure["modules"][module_type] += 1

                    # 统计类和函数
                    for node in ast.walk(tree):
                        if isinstance(node, ast.ClassDef):
                            structure["classes"][module_type] += 1
                        elif isinstance(node, ast.FunctionDef):
                            structure["functions"][module_type] += 1
                        elif isinstance(node, (ast.Import, ast.ImportFrom)):
                            structure["imports"][module_type] += 1

            except Exception as e:
                self.logger.debug(f"分析文件失败 {py_file}: {e}")

        return structure

    def _get_module_type(self, file_path: Path) -> str:
        """获取模块类型"""
        parts = file_path.parts
        if "utils" in parts:
            return "utils"
        elif "core" in parts:
            return "core"
        elif "gui" in parts:
            return "gui"
        elif "deployment" in parts:
            return "deployment"
        elif "optimization" in parts:
            return "optimization"
        elif "data" in parts:
            return "data"
        else:
            return "other"

    def _analyze_quality(self) -> Dict[str, Any]:
        """分析代码质量"""
        quality = {
            "error_handling": 0,
            "logging_usage": 0,
            "docstrings": 0,
            "type_hints": 0,
            "context_managers": 0,
            "statistics_tracking": 0,
        }

        for py_file in iter_runtime_python_files(self.root_dir):
            if "test" in str(py_file).lower():
                continue

            try:
                with open(py_file, "r", encoding="utf-8") as f:
                    content = f.read()

                    # 检查错误处理
                    if "except" in content or "ErrorHandler" in content:
                        quality["error_handling"] += 1

                    # 检查日志使用
                    if "logger." in content or "logging." in content:
                        quality["logging_usage"] += 1

                    # 检查文档字符串
                    if '"""' in content or "'''" in content:
                        quality["docstrings"] += 1

                    # 检查类型提示
                    if "->" in content or ": Optional[" in content or ": Dict[" in content:
                        quality["type_hints"] += 1

                    # 检查上下文管理器
                    if "__enter__" in content and "__exit__" in content:
                        quality["context_managers"] += 1

                    # 检查统计跟踪
                    if "get_statistics" in content and "reset_statistics" in content:
                        quality["statistics_tracking"] += 1

            except Exception as e:
                self.logger.debug(f"质量分析失败 {py_file}: {e}")

        return quality

    def _analyze_consistency(self) -> Dict[str, Any]:
        """分析代码一致性"""
        consistency = {
            "config_usage": 0,
            "logger_usage": 0,
            "error_handler_usage": 0,
            "common_init_usage": 0,
            "create_pattern": 0,
        }

        for py_file in iter_runtime_python_files(self.root_dir):
            if "test" in str(py_file).lower():
                continue

            try:
                with open(py_file, "r", encoding="utf-8") as f:
                    content = f.read()

                    # 检查配置使用
                    if "ConfigManager" in content or "config.get" in content:
                        consistency["config_usage"] += 1

                    # 检查日志使用
                    if "logger" in content.lower():
                        consistency["logger_usage"] += 1

                    # 检查错误处理使用
                    if "ErrorHandler" in content or "error_handler" in content:
                        consistency["error_handler_usage"] += 1

                    # 检查统一初始化使用
                    if "common_init" in content or "init_common_modules" in content:
                        consistency["common_init_usage"] += 1

                    # 检查create模式
                    if "def create_" in content:
                        consistency["create_pattern"] += 1

            except Exception as e:
                self.logger.debug(f"一致性分析失败 {py_file}: {e}")

        return consistency

    def _analyze_completeness(self) -> Dict[str, Any]:
        """分析代码完整性"""
        completeness = {
            "has_tests": False,
            "has_docs": False,
            "has_requirements": False,
            "has_config": False,
            "has_readme": False,
            "test_coverage": 0,
        }

        project_root = resolve_project_root(self.root_dir)

        # 检查测试
        test_dir = project_root / "tests"
        if test_dir.exists():
            completeness["has_tests"] = True
            test_files = list(test_dir.rglob("test_*.py"))
            completeness["test_coverage"] = len(test_files)

        # 检查文档
        docs_dir = project_root / "docs"
        if docs_dir.exists():
            completeness["has_docs"] = True

        # 检查requirements
        req_files = list(project_root.glob("requirements*.txt"))
        if req_files:
            completeness["has_requirements"] = True

        # 检查config
        config_file = project_root / "config.yaml"
        if config_file.exists():
            completeness["has_config"] = True

        # 检查README
        readme_files = list(project_root.glob("README*.md")) + list(project_root.glob("使用说明*.md"))
        if readme_files:
            completeness["has_readme"] = True

        return completeness

    def _identify_issues(self) -> List[Dict[str, Any]]:
        """识别问题"""
        issues = []

        # 检查错误处理中的问题
        error_file = self.root_dir / "utils" / "error.py"
        if error_file.exists():
            with open(error_file, "r", encoding="utf-8") as f:
                content = f.read()
                if "@staticmethod" in content and "def reset_statistics():" in content:
                    # 检查缩进问题
                    lines = content.split("\n")
                    for i, line in enumerate(lines):
                        if "def reset_statistics():" in line:
                            if i > 0 and "@staticmethod" in lines[i - 1]:
                                # 检查缩进
                                if line.startswith("def"):
                                    issues.append(
                                        {
                                            "type": "indentation",
                                            "file": str(error_file),
                                            "line": i + 1,
                                            "severity": "medium",
                                            "description": "reset_statistics方法可能缩进不正确",
                                        }
                                    )

        return issues

    def _generate_recommendations(self) -> List[str]:
        """生成改进建议"""
        recommendations = []

        # 基于分析结果生成建议
        if self.analysis_results["completeness"]["test_coverage"] < 10:
            recommendations.append("增加测试覆盖率，建议至少10个测试文件")

        if self.analysis_results["quality"]["type_hints"] < self.analysis_results["structure"]["total_files"] * 0.5:
            recommendations.append("增加类型提示的使用，提高代码可读性和IDE支持")

        if (
            self.analysis_results["consistency"]["common_init_usage"]
            < self.analysis_results["structure"]["total_files"] * 0.3
        ):
            recommendations.append("更多模块应使用common_init进行统一初始化")

        return recommendations

    def generate_report(self) -> str:
        """生成分析报告"""
        report = []
        report.append("=" * 80)
        report.append("代码库分析报告")
        report.append("=" * 80)
        report.append("")

        # 结构分析
        report.append("## 1. 代码结构分析")
        report.append(f"总文件数: {self.analysis_results['structure']['total_files']}")
        report.append(f"总代码行数: {self.analysis_results['structure']['total_lines']}")
        report.append("模块分布:")
        for module_type, count in self.analysis_results["structure"]["modules"].items():
            report.append(f"  - {module_type}: {count} 个文件")
        report.append("")

        # 质量分析
        report.append("## 2. 代码质量分析")
        total_files = self.analysis_results["structure"]["total_files"]
        if total_files > 0:
            report.append(f"错误处理覆盖率: {self.analysis_results['quality']['error_handling']/total_files*100:.1f}%")
            report.append(f"日志使用覆盖率: {self.analysis_results['quality']['logging_usage']/total_files*100:.1f}%")
            report.append(f"文档字符串覆盖率: {self.analysis_results['quality']['docstrings']/total_files*100:.1f}%")
            report.append(f"类型提示覆盖率: {self.analysis_results['quality']['type_hints']/total_files*100:.1f}%")
            report.append(f"上下文管理器支持: {self.analysis_results['quality']['context_managers']} 个模块")
            report.append(f"统计跟踪支持: {self.analysis_results['quality']['statistics_tracking']} 个模块")
        report.append("")

        # 一致性分析
        report.append("## 3. 代码一致性分析")
        if total_files > 0:
            report.append(
                f"配置管理使用率: {self.analysis_results['consistency']['config_usage']/total_files*100:.1f}%"
            )
            report.append(
                f"日志系统使用率: {self.analysis_results['consistency']['logger_usage']/total_files*100:.1f}%"
            )
            report.append(
                f"错误处理使用率: {self.analysis_results['consistency']['error_handler_usage']/total_files*100:.1f}%"
            )
            report.append(
                f"统一初始化使用率: {self.analysis_results['consistency']['common_init_usage']/total_files*100:.1f}%"
            )
        report.append("")

        # 完整性分析
        report.append("## 4. 代码完整性分析")
        completeness = self.analysis_results["completeness"]
        report.append(f"测试框架: {'YES' if completeness['has_tests'] else 'NO'}")
        report.append(f"测试文件数: {completeness['test_coverage']}")
        report.append(f"文档目录: {'YES' if completeness['has_docs'] else 'NO'}")
        report.append(f"依赖文件: {'YES' if completeness['has_requirements'] else 'NO'}")
        report.append(f"配置文件: {'YES' if completeness['has_config'] else 'NO'}")
        report.append(f"说明文档: {'YES' if completeness['has_readme'] else 'NO'}")
        report.append("")

        # 问题
        if self.analysis_results["issues"]:
            report.append("## 5. 发现的问题")
            for issue in self.analysis_results["issues"]:
                report.append(f"  - [{issue['severity']}] {issue['file']}:{issue['line']} - {issue['description']}")
            report.append("")

        # 建议
        if self.analysis_results["recommendations"]:
            report.append("## 6. 改进建议")
            for i, rec in enumerate(self.analysis_results["recommendations"], 1):
                report.append(f"  {i}. {rec}")
            report.append("")

        report.append("=" * 80)

        return "\n".join(report)


def analyze_codebase(root_dir: str = "yolov8", logger: Optional[logging.Logger] = None) -> Dict[str, Any]:
    """
    分析代码库

    Args:
        root_dir: 代码根目录
        logger: 日志记录器

    Returns:
        分析结果字典
    """
    analyzer = CodeAnalyzer(root_dir, logger)
    return analyzer.analyze()


def generate_analysis_report(root_dir: str = "yolov8", logger: Optional[logging.Logger] = None) -> str:
    """
    生成分析报告

    Args:
        root_dir: 代码根目录
        logger: 日志记录器

    Returns:
        分析报告字符串
    """
    analyzer = CodeAnalyzer(root_dir, logger)
    analyzer.analyze()
    return analyzer.generate_report()
