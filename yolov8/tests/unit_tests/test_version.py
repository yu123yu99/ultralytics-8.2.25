#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
版本管理模块单元测试
"""

import unittest
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(project_root))

from yolov8.version import (  # noqa: E402
    __version__,
    __version_info__,
    __release_date__,
    SemanticVersion,
    parse_version,
    compare_versions,
    is_compatible,
    get_version_info,
)


class TestVersionInfo(unittest.TestCase):
    """版本信息测试"""

    def test_version_format(self):
        """测试版本格式"""
        self.assertIsInstance(__version__, str)
        self.assertRegex(__version__, r"^\d+\.\d+\.\d+")

    def test_version_info_tuple(self):
        """测试版本信息元组"""
        self.assertIsInstance(__version_info__, tuple)
        self.assertEqual(len(__version_info__), 3)
        self.assertTrue(all(isinstance(x, int) for x in __version_info__))

    def test_release_date_format(self):
        """测试发布日期格式"""
        self.assertIsInstance(__release_date__, str)
        self.assertRegex(__release_date__, r"^\d{4}-\d{2}-\d{2}")

    def test_get_version_info(self):
        """测试获取版本信息"""
        info = get_version_info()
        self.assertIn("version", info)
        self.assertIn("release_date", info)
        # python_version可能不在返回结果中
        self.assertIsInstance(info["version"], str)


class TestSemanticVersion(unittest.TestCase):
    """语义化版本类测试"""

    def test_parse_basic_version(self):
        """测试解析基本版本"""
        v = parse_version("1.2.3")
        self.assertEqual(v.major, 1)
        self.assertEqual(v.minor, 2)
        self.assertEqual(v.patch, 3)
        self.assertIsNone(v.prerelease)

    def test_parse_prerelease_version(self):
        """测试解析预发布版本"""
        v = parse_version("2.0.0-alpha")
        self.assertEqual(v.major, 2)
        self.assertEqual(v.minor, 0)
        self.assertEqual(v.patch, 0)
        self.assertEqual(v.prerelease, "alpha")

    def test_version_comparison(self):
        """测试版本比较"""
        v1 = parse_version("1.0.0")
        v2 = parse_version("1.0.1")
        v3 = parse_version("1.1.0")
        v4 = parse_version("2.0.0")

        self.assertTrue(v1 < v2)
        self.assertTrue(v2 < v3)
        self.assertTrue(v3 < v4)
        self.assertTrue(v1 < v4)

    def test_version_equality(self):
        """测试版本相等"""
        v1 = parse_version("1.0.0")
        v2 = parse_version("1.0.0")
        self.assertEqual(v1, v2)

    def test_prerelease_comparison(self):
        """测试预发布版本比较"""
        v1 = parse_version("1.0.0-alpha")
        v2 = parse_version("1.0.0-beta")
        v3 = parse_version("1.0.0")

        # 预发布版本小于正式版本
        self.assertTrue(v1 < v3)
        self.assertTrue(v2 < v3)

    def test_prerelease_numeric_identifiers_follow_semver_order(self):
        versions = [
            parse_version(value)
            for value in (
                "1.0.0-alpha",
                "1.0.0-alpha.1",
                "1.0.0-alpha.beta",
                "1.0.0-beta",
                "1.0.0-beta.2",
                "1.0.0-beta.11",
                "1.0.0-rc.1",
                "1.0.0",
            )
        ]

        self.assertEqual(sorted(reversed(versions)), versions)

    def test_build_metadata_does_not_change_precedence_or_hash(self):
        first = parse_version("1.2.3+build.1")
        second = parse_version("1.2.3+build.2")

        self.assertEqual(first, second)
        self.assertEqual(hash(first), hash(second))

    def test_numeric_identifiers_reject_leading_zeroes(self):
        for value in ("01.0.0", "1.01.0", "1.0.01", "1.0.0-beta.01"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_version(value)

    def test_version_string(self):
        """测试版本字符串表示"""
        v = parse_version("1.2.3-beta")
        self.assertEqual(str(v), "1.2.3-beta")


class TestVersionFunctions(unittest.TestCase):
    """版本函数测试"""

    def test_parse_version(self):
        """测试解析版本"""
        v = parse_version("1.2.3")
        self.assertIsInstance(v, SemanticVersion)
        self.assertEqual(v.major, 1)

    def test_compare_versions(self):
        """测试比较版本"""
        # compare_versions返回int: -1,0,1
        self.assertEqual(compare_versions("1.1.0", "1.0.0"), 1)  # 大于
        self.assertEqual(compare_versions("1.0.0", "1.1.0"), -1)  # 小于
        self.assertEqual(compare_versions("1.0.0", "1.0.0"), 0)  # 等于

    def test_is_compatible(self):
        """测试兼容性检查"""
        # 次版本兼容（主版本相同，当前>=要求）
        self.assertTrue(is_compatible("1.0.0", "1.2.0"))
        self.assertTrue(is_compatible("1.2.0", "1.2.5"))

        # 主版本不兼容
        self.assertFalse(is_compatible("1.0.0", "2.0.0"))

        # 当前版本小于要求版本
        self.assertFalse(is_compatible("1.5.0", "1.2.0"))


if __name__ == "__main__":
    unittest.main()
