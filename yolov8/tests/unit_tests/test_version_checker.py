#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
版本兼容性检查工具单元测试
"""
import unittest
from unittest.mock import patch, MagicMock
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from yolov8.utils.version_checker import (
    check_python_version,
    parse_version_requirement,
    compare_versions,
    check_dependency,
    generate_compatibility_report
)


class TestPythonVersionChecking(unittest.TestCase):
    """Python版本检查测试"""
    
    def test_check_python_version(self):
        """测试Python版本检查"""
        is_ok, msg = check_python_version()
        self.assertIsInstance(is_ok, bool)
        self.assertIsInstance(msg, str)
        self.assertIn("Python", msg)


class TestVersionRequirementParsing(unittest.TestCase):
    """版本要求解析测试"""
    
    def test_parse_greater_equal(self):
        """测试解析>=运算符"""
        operator, version = parse_version_requirement(">=2.0.0")
        self.assertEqual(operator, ">=")
        self.assertEqual(version, "2.0.0")
    
    def test_parse_equal(self):
        """测试解析==运算符"""
        operator, version = parse_version_requirement("==1.0.0")
        self.assertEqual(operator, "==")
        self.assertEqual(version, "1.0.0")
    
    def test_parse_less_than(self):
        """测试解析<运算符"""
        operator, version = parse_version_requirement("<3.0.0")
        self.assertEqual(operator, "<")
        self.assertEqual(version, "3.0.0")


class TestVersionComparison(unittest.TestCase):
    """版本比较测试"""
    
    def test_greater_than(self):
        """测试大于比较"""
        self.assertTrue(compare_versions("2.0.0", ">", "1.0.0"))
        self.assertFalse(compare_versions("1.0.0", ">", "2.0.0"))
    
    def test_greater_equal(self):
        """测试大于等于比较"""
        self.assertTrue(compare_versions("2.0.0", ">=", "2.0.0"))
        self.assertTrue(compare_versions("2.1.0", ">=", "2.0.0"))
    
    def test_less_than(self):
        """测试小于比较"""
        self.assertTrue(compare_versions("1.0.0", "<", "2.0.0"))
        self.assertFalse(compare_versions("2.0.0", "<", "1.0.0"))
    
    def test_equal(self):
        """测试等于比较"""
        self.assertTrue(compare_versions("1.0.0", "==", "1.0.0"))
        self.assertFalse(compare_versions("1.0.0", "==", "1.0.1"))
    
    def test_not_equal(self):
        """测试不等于比较"""
        self.assertTrue(compare_versions("1.0.0", "!=", "1.0.1"))
        self.assertFalse(compare_versions("1.0.0", "!=", "1.0.0"))


class TestDependencyChecking(unittest.TestCase):
    """依赖检查测试"""
    
    @patch('importlib.metadata.version')
    def test_check_installed_dependency(self, mock_version):
        """测试检查已安装的依赖"""
        mock_version.return_value = "2.0.0"
        is_ok, msg = check_dependency("test-package", ">=1.0.0")
        self.assertTrue(is_ok)
        self.assertIn("test-package", msg)
    
    @patch('importlib.metadata.version')
    def test_check_version_mismatch(self, mock_version):
        """测试版本不匹配"""
        mock_version.return_value = "0.9.0"
        is_ok, msg = check_dependency("test-package", ">=1.0.0")
        self.assertFalse(is_ok)
        self.assertIn("test-package", msg)


class TestCompatibilityReport(unittest.TestCase):
    """兼容性报告测试"""
    
    def test_generate_report_structure(self):
        """测试生成报告结构"""
        report = generate_compatibility_report()
        
        # 检查报告结构
        self.assertIn("python", report)
        self.assertIn("core_dependencies", report)
        self.assertIn("optional_dependencies", report)
        self.assertIn("summary", report)
        
        # 检查摘要结构
        summary = report["summary"]
        self.assertIn("total_issues", summary)
        self.assertIn("critical_issues", summary)
        self.assertIn("warnings", summary)


if __name__ == '__main__':
    unittest.main()
