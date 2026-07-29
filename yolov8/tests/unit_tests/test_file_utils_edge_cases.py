#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""文件工具边界情况测试。"""

import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from yolov8.utils.common.file import (
    ensure_dir_exists,
    ensure_file_exists,
    safe_copy_file,
    validate_model_path,
)


class TestFileUtilsEdgeCases(unittest.TestCase):
    """文件工具边界情况测试类。"""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil

        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_very_long_path(self):
        long_name = "a" * 200
        long_path = Path(self.temp_dir) / long_name

        try:
            ensure_dir_exists(long_path, create=True)
            self.assertTrue(os.path.exists(long_path))
        except (OSError, ValueError):
            pass

    def test_path_with_special_characters(self):
        special_chars = ['test<>:"|?*file.txt', "test file.txt", "test\tfile.txt"]

        for special_name in special_chars:
            try:
                if os.name == "nt" and any(char in special_name for char in '<>:"|?*'):
                    continue

                test_file = Path(self.temp_dir) / special_name
                with open(test_file, "w") as handle:
                    handle.write("test")

                result = ensure_file_exists(test_file, raise_error=False)
                self.assertTrue(result)
            except (OSError, ValueError):
                pass

    def test_empty_file(self):
        empty_file = Path(self.temp_dir) / "empty.txt"
        with open(empty_file, "w"):
            pass

        result = ensure_file_exists(empty_file, raise_error=False)
        self.assertTrue(result)

    def test_readonly_file(self):
        readonly_file = Path(self.temp_dir) / "readonly.txt"
        with open(readonly_file, "w") as handle:
            handle.write("test")

        os.chmod(readonly_file, stat.S_IREAD)

        try:
            result = ensure_file_exists(readonly_file, raise_error=False)
            self.assertTrue(result)
        finally:
            os.chmod(readonly_file, stat.S_IWRITE)

    def test_linked_file(self):
        original_file = Path(self.temp_dir) / "original.txt"
        with open(original_file, "w") as handle:
            handle.write("test")

        linked_path = Path(self.temp_dir) / "linked.txt"
        try:
            os.symlink(original_file, linked_path)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314 or exc.errno in {1, 13}:
                os.link(original_file, linked_path)
            else:
                raise

        result = ensure_file_exists(linked_path, raise_error=False)
        self.assertTrue(result)

    def test_validate_model_path_with_empty_string(self):
        with self.assertRaises((ValueError, FileNotFoundError)):
            validate_model_path("")

    def test_validate_model_path_with_none(self):
        with self.assertRaises((ValueError, TypeError)):
            validate_model_path(None)

    def test_safe_copy_to_existing_file(self):
        source_file = Path(self.temp_dir) / "source.txt"
        dest_file = Path(self.temp_dir) / "dest.txt"

        with open(source_file, "w") as handle:
            handle.write("source content")

        with open(dest_file, "w") as handle:
            handle.write("existing content")

        result = safe_copy_file(source_file, dest_file, overwrite=False)
        self.assertFalse(result)

        result = safe_copy_file(source_file, dest_file, overwrite=True)
        self.assertTrue(result)

        with open(dest_file, "r") as handle:
            self.assertEqual(handle.read(), "source content")

    def test_safe_copy_large_file(self):
        source_file = Path(self.temp_dir) / "large_source.txt"
        dest_file = Path(self.temp_dir) / "large_dest.txt"

        with open(source_file, "wb") as handle:
            handle.write(b"0" * (1024 * 1024))

        result = safe_copy_file(source_file, dest_file, overwrite=True)
        self.assertTrue(result)
        self.assertEqual(os.path.getsize(source_file), os.path.getsize(dest_file))

    def test_ensure_dir_exists_with_permissions(self):
        test_dir = Path(self.temp_dir) / "perm_test"
        result = ensure_dir_exists(test_dir, create=True)

        self.assertEqual(result, test_dir)
        self.assertTrue(os.path.exists(test_dir))
        self.assertTrue(os.path.isdir(test_dir))


if __name__ == "__main__":
    unittest.main()
