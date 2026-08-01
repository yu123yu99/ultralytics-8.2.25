#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
版本更新脚本单元测试
"""

import unittest
from unittest.mock import mock_open, patch
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(project_root))

# 导入脚本中的函数
sys.path.insert(0, str(project_root / "scripts"))
import bump_version  # noqa: E402


class TestVersionParsing(unittest.TestCase):
    """版本解析测试"""

    @patch("builtins.open", new_callable=mock_open, read_data='__version__ = "1.0.0"')
    @patch("pathlib.Path.read_text")
    def test_parse_current_version(self, mock_read_text, mock_file):
        """测试解析当前版本"""
        mock_read_text.return_value = '__version__ = "1.2.3"'

        major, minor, patch, pre = bump_version.parse_current_version()

        self.assertEqual(major, 1)
        self.assertEqual(minor, 2)
        self.assertEqual(patch, 3)
        self.assertIsNone(pre)

    @patch("pathlib.Path.read_text")
    def test_parse_prerelease_version(self, mock_read_text):
        """测试解析预发布版本"""
        mock_read_text.return_value = '__version__ = "2.0.0-alpha"'

        major, minor, patch, pre = bump_version.parse_current_version()

        self.assertEqual(major, 2)
        self.assertEqual(minor, 0)
        self.assertEqual(patch, 0)
        self.assertEqual(pre, "alpha")


class TestVersionBumping(unittest.TestCase):
    """版本递增测试"""

    @patch("bump_version.parse_current_version")
    def test_bump_patch(self, mock_parse):
        """测试递增patch版本"""
        mock_parse.return_value = (1, 0, 0, None)

        new_version = bump_version.bump_version("patch")

        self.assertEqual(new_version, "1.0.1")

    @patch("bump_version.parse_current_version")
    def test_bump_minor(self, mock_parse):
        """测试递增minor版本"""
        mock_parse.return_value = (1, 2, 3, None)

        new_version = bump_version.bump_version("minor")

        self.assertEqual(new_version, "1.3.0")  # patch重置为0

    @patch("bump_version.parse_current_version")
    def test_bump_major(self, mock_parse):
        """测试递增major版本"""
        mock_parse.return_value = (1, 2, 3, None)

        new_version = bump_version.bump_version("major")

        self.assertEqual(new_version, "2.0.0")  # minor和patch重置为0

    @patch("bump_version.parse_current_version")
    def test_bump_with_prerelease(self, mock_parse):
        """测试添加预发布标识"""
        mock_parse.return_value = (1, 0, 0, None)

        new_version = bump_version.bump_version("minor", prerelease="beta")

        self.assertEqual(new_version, "1.1.0-beta")

    def test_bump_invalid_type(self):
        """测试无效的递增类型"""
        with self.assertRaises(ValueError):
            bump_version.bump_version("invalid")


class TestFileUpdates(unittest.TestCase):
    """文件更新测试"""

    @patch("pathlib.Path.write_text")
    @patch("pathlib.Path.read_text")
    def test_update_version_file(self, mock_read, mock_write):
        """测试更新version.py"""
        mock_read.return_value = """
__version__ = "1.0.0"
__version_info__ = (1, 0, 0)
__release_date__ = "2026-01-01"
"""

        bump_version.update_version_file("1.0.1")

        # 验证write_text被调用
        mock_write.assert_called_once()
        written_content = mock_write.call_args[0][0]

        # 验证版本号被更新
        self.assertIn('__version__ = "1.0.1"', written_content)
        self.assertIn("__version_info__ = (1, 0, 1)", written_content)
        # 验证日期被更新
        self.assertIn("__release_date__", written_content)

    @patch("pathlib.Path.write_text")
    @patch("pathlib.Path.read_text")
    def test_update_version_file_with_prerelease(self, mock_read, mock_write):
        """预发布版本应保留字符串标识并同步三段版本元组。"""
        mock_read.return_value = """
__version__ = "1.0.0"
__version_info__ = (1, 0, 0)
__release_date__ = "2026-01-01"
"""

        bump_version.update_version_file("1.0.1-rc.1")

        written_content = mock_write.call_args[0][0]
        self.assertIn('__version__ = "1.0.1-rc.1"', written_content)
        self.assertIn("__version_info__ = (1, 0, 1)", written_content)

    @patch("pathlib.Path.write_text")
    def test_update_version_file_rejects_invalid_version(self, mock_write):
        """无效版本不得写入版本文件。"""
        with self.assertRaises(ValueError):
            bump_version.update_version_file("1.0")

        mock_write.assert_not_called()

    @patch("pathlib.Path.write_text")
    @patch("pathlib.Path.read_text")
    def test_update_changelog(self, mock_read, mock_write):
        """测试更新CHANGELOG.md"""
        mock_read.return_value = """
# Changelog

## [Unreleased]

## [1.0.0] - 2026-01-01
"""

        bump_version.update_changelog("1.0.1")

        mock_write.assert_called_once()
        written_content = mock_write.call_args[0][0]

        # 验证新版本条目被添加
        self.assertIn("[1.0.1]", written_content)
        self.assertIn("### Added", written_content)
        self.assertIn("### Changed", written_content)
        self.assertIn("### Fixed", written_content)


class TestGitOperations(unittest.TestCase):
    """Git操作测试"""

    @patch("subprocess.run")
    def test_create_git_tag_dry_run(self, mock_run):
        """测试dry-run模式不执行Git命令"""
        bump_version.create_git_tag("1.0.1", dry_run=True)

        # dry-run模式下不应该调用subprocess.run
        mock_run.assert_not_called()

    @patch("subprocess.run")
    def test_create_git_tag_actual(self, mock_run):
        """测试实际执行Git命令"""
        bump_version.create_git_tag("1.0.1", dry_run=False)

        # 应该调用3次：add, commit, tag
        self.assertEqual(mock_run.call_count, 3)

        # 验证命令包含正确的版本号
        calls = [str(call) for call in mock_run.call_args_list]
        combined = "".join(calls)
        self.assertIn("1.0.1", combined)
        self.assertIn("v1.0.1", combined)


class TestEdgeCases(unittest.TestCase):
    """边界情况测试"""

    @patch("bump_version.parse_current_version")
    def test_bump_from_large_version(self, mock_parse):
        """测试从大版本号递增"""
        mock_parse.return_value = (99, 99, 99, None)

        new_version = bump_version.bump_version("patch")
        self.assertEqual(new_version, "99.99.100")

    @patch("bump_version.parse_current_version")
    def test_bump_major_resets_all(self, mock_parse):
        """测试major递增重置所有次版本"""
        mock_parse.return_value = (5, 10, 20, None)

        new_version = bump_version.bump_version("major")
        self.assertEqual(new_version, "6.0.0")


if __name__ == "__main__":
    unittest.main()
