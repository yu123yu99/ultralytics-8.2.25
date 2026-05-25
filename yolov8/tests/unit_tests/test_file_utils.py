#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件工具单元测试
测试文件验证、路径检查等功能
"""
import unittest
import os
import tempfile
from pathlib import Path
import sys

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from yolov8.utils.common.file import (
    ensure_file_exists,
    ensure_dir_exists,
    validate_model_path,
    safe_copy_file
)


class TestFileUtils(unittest.TestCase):
    """文件工具测试类"""
    
    def setUp(self):
        """测试前准备"""
        self.temp_dir = tempfile.mkdtemp()
        self.test_file = (Path(self.temp_dir) / 'test.txt')
        self.test_dir = (Path(self.temp_dir) / 'test_dir')
        
        # 创建测试文件
        with open(self.test_file, 'w') as f:
            f.write('test content')
    
    def tearDown(self):
        """测试后清理"""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_ensure_file_exists_success(self):
        """测试文件存在检查（成功）"""
        result = ensure_file_exists(self.test_file, raise_error=False)
        self.assertTrue(result)
    
    def test_ensure_file_exists_failure(self):
        """测试文件存在检查（失败）"""
        nonexistent_file = (Path(self.temp_dir) / 'nonexistent.txt')
        result = ensure_file_exists(nonexistent_file, raise_error=False)
        self.assertFalse(result)
    
    def test_ensure_file_exists_raises_error(self):
        """测试文件不存在时抛出异常"""
        nonexistent_file = (Path(self.temp_dir) / 'nonexistent.txt')
        with self.assertRaises(FileNotFoundError):
            ensure_file_exists(nonexistent_file, raise_error=True)
    
    def test_ensure_dir_exists_create(self):
        """测试目录创建"""
        new_dir = (Path(self.temp_dir) / 'new_dir')
        result = ensure_dir_exists(new_dir, create=True)
        self.assertTrue(os.path.exists(new_dir))
        self.assertIsInstance(result, Path)
    
    def test_validate_model_path_success(self):
        """测试模型路径验证（成功）"""
        # 创建一个假的模型文件
        model_file = (Path(self.temp_dir) / 'model.pt')
        with open(model_file, 'w') as f:
            f.write('fake model')
        
        result = validate_model_path(model_file)
        self.assertIsInstance(result, Path)
    
    def test_validate_model_path_invalid_extension(self):
        """测试模型路径验证（无效扩展名）"""
        invalid_file = (Path(self.temp_dir) / 'model.txt')
        with open(invalid_file, 'w') as f:
            f.write('not a model')
        
        with self.assertRaises(ValueError):
            validate_model_path(invalid_file, allowed_extensions=['.pt', '.onnx'])
    
    def test_safe_copy_file_success(self):
        """测试安全文件复制（成功）"""
        dest_file = (Path(self.temp_dir) / 'copied.txt')
        result = safe_copy_file(self.test_file, dest_file, overwrite=True)
        self.assertTrue(result)
        self.assertTrue(os.path.exists(dest_file))
    
    def test_safe_copy_file_source_not_exists(self):
        """测试安全文件复制（源文件不存在）"""
        nonexistent_file = (Path(self.temp_dir) / 'nonexistent.txt')
        dest_file = (Path(self.temp_dir) / 'dest.txt')
        result = safe_copy_file(nonexistent_file, dest_file)
        self.assertFalse(result)


if __name__ == '__main__':
    unittest.main()
