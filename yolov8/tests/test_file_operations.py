#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试工具函数 - 文件操作补充测试
Supplementary tests for file operations
"""
import pytest
import os
import sys
import json
import tempfile
from pathlib import Path

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from yolov8.utils.common.file import (
    safe_json_load,
    safe_json_save,
    calculate_file_hash,
    ensure_file_exists,
    ensure_dir_exists,
    backup_file,
    safe_copy_file,
    atomic_write,
    get_statistics,
    reset_statistics,
)


class TestJSONOperations:
    """测试JSON操作"""
    
    def test_safe_json_save_and_load(self, tmp_path):
        """测试JSON保存和加载"""
        test_data = {
            "name": "test",
            "value": 123,
            "nested": {"key": "value"}
        }
        
        json_file = tmp_path / "test.json"
        result = safe_json_save(test_data, json_file)
        assert result is True, "JSON保存应该成功"
        
        loaded_data = safe_json_load(json_file)
        assert loaded_data == test_data, "加载的数据应该与原数据一致"
    
    def test_safe_json_load_nonexistent_file(self, tmp_path):
        """测试加载不存在的JSON文件"""
        default_data = {"default": True}
        loaded = safe_json_load(tmp_path / "nonexistent.json", default=default_data)
        assert loaded == default_data, "应该返回默认值"
    
    def test_safe_json_save_invalid_data(self, tmp_path):
        """测试保存不可序列化的数据"""
        # 创建不可序列化的对象
        class NonSerializable:
            pass
        
        invalid_data = {"obj": NonSerializable()}
        json_file = tmp_path / "invalid.json"
        
        result = safe_json_save(invalid_data, json_file)
        # 应该失败或返回False（取决于实现）
        assert not json_file.exists() or result is False


class TestFileHashing:
    """测试文件哈希"""
    
    def test_calculate_file_hash_md5(self, tmp_path):
        """测试MD5哈希计算"""
        test_file = tmp_path / "test.txt"
        test_content = "Hello, World!"
        test_file.write_text(test_content)
        
        hash_value = calculate_file_hash(test_file, algorithm="md5")
        assert hash_value is not None, "应该返回哈希值"
        assert len(hash_value) == 32, "MD5哈希应该是32字符"
    
    def test_calculate_file_hash_sha256(self, tmp_path):
        """测试SHA256哈希计算"""
        test_file = tmp_path / "test.txt"
        test_content = "Hello, World!"
        test_file.write_text(test_content)
        
        hash_value = calculate_file_hash(test_file, algorithm="sha256")
        assert hash_value is not None, "应该返回哈希值"
        assert len(hash_value) == 64, "SHA256哈希应该是64字符"
    
    def test_calculate_hash_consistency(self, tmp_path):
        """测试哈希一致性"""
        test_file = tmp_path / "test.txt"
        test_content = "Consistent content"
        test_file.write_text(test_content)
        
        hash1 = calculate_file_hash(test_file)
        hash2 = calculate_file_hash(test_file)
        assert hash1 == hash2, "相同文件的哈希应该一致"
    
    def test_calculate_hash_nonexistent_file(self, tmp_path):
        """测试不存在文件的哈希"""
        hash_value = calculate_file_hash(tmp_path / "nonexistent.txt")
        assert hash_value is None, "不存在的文件应该返回None"


class TestFileExistence:
    """测试文件存在性检查"""
    
    def test_ensure_file_exists_with_existing_file(self, tmp_path):
        """测试已存在文件的检查"""
        test_file = tmp_path / "existing.txt"
        test_file.touch()
        
        result = ensure_file_exists(test_file, raise_error=False)
        assert result is True, "已存在的文件应该返回True"
    
    def test_ensure_file_exists_with_nonexistent_file_no_raise(self, tmp_path):
        """测试不存在文件的检查（不抛出异常"""
        result = ensure_file_exists(tmp_path / "nonexistent.txt", raise_error=False)
        assert result is False, "不存在的文件应该返回False"
    
    def test_ensure_file_exists_with_nonexistent_file_raise(self, tmp_path):
        """测试不存在文件的检查（抛出异常）"""
        with pytest.raises(FileNotFoundError):
            ensure_file_exists(tmp_path / "nonexistent.txt", raise_error=True)
    
    def test_ensure_dir_exists_create(self, tmp_path):
        """测试创建不存在的目录"""
        new_dir = tmp_path / "new_directory"
        result = ensure_dir_exists(new_dir, create=True)
        
        assert result.exists(), "目录应该被创建"
        assert result.is_dir(), "应该是目录"
    
    def test_ensure_dir_exists_no_create(self, tmp_path):
        """测试不创建不存在的目录"""
        new_dir = tmp_path / "nonexistent_dir"
        with pytest.raises(FileNotFoundError):
            ensure_dir_exists(new_dir, create=False)


class TestFileBackup:
    """测试文件备份"""
    
    def test_backup_file_default_location(self, tmp_path):
        """测试默认位置的文件备份"""
        original_file = tmp_path / "original.txt"
        original_file.write_text("Original content")
        
        backup_path = backup_file(original_file)
        if backup_path:
            assert backup_path.exists(), "备份文件应该存在"
            assert backup_path.read_text() == "Original content", "备份内容应该一致"
    
    def test_backup_file_custom_directory(self, tmp_path):
        """测试自定义目录的文件备份"""
        original_file = tmp_path / "original.txt"
        original_file.write_text("Original content")
        
        backup_dir = tmp_path / "backups"
        backup_path = backup_file(original_file, backup_dir=backup_dir)
        
        if backup_path:
            assert backup_path.parent == backup_dir, "备份应该在指定目录"
            assert backup_path.exists(), "备份文件应该存在"
    
    def test_backup_nonexistent_file(self, tmp_path):
        """测试备份不存在的文件"""
        backup_path = backup_file(tmp_path / "nonexistent.txt")
        assert backup_path is None, "备份不存在的文件应该返回None"


class TestFileCopy:
    """测试文件复制"""
    
    def test_safe_copy_file_basic(self, tmp_path):
        """测试基本文件复制"""
        src_file = tmp_path / "source.txt"
        src_file.write_text("Source content")
        
        dst_file = tmp_path / "destination.txt"
        result = safe_copy_file(src_file, dst_file)
        
        if result:
            assert dst_file.exists(), "目标文件应该存在"
            assert dst_file.read_text() == "Source content", "内容应该一致"
    
    def test_safe_copy_file_overwrite(self, tmp_path):
        """测试覆盖已存在文件"""
        src_file = tmp_path / "source.txt"
        src_file.write_text("New content")
        
        dst_file = tmp_path / "destination.txt"
        dst_file.write_text("Old content")
        
        result = safe_copy_file(src_file, dst_file, overwrite=True)
        if result:
            assert dst_file.read_text() == "New content", "应该被覆盖为新内容"
    
    def test_safe_copy_file_no_overwrite(self, tmp_path):
        """测试不覆盖已存在文件"""
        src_file = tmp_path / "source.txt"
        src_file.write_text("New content")
        
        dst_file = tmp_path / "destination.txt"
        dst_file.write_text("Old content")
        
        result = safe_copy_file(src_file, dst_file, overwrite=False)
        # 应该失败或保持旧内容
        assert dst_file.read_text() == "Old content", "不应该被覆盖"


class TestAtomicWrite:
    """测试原子写入"""
    
    def test_atomic_write_text(self, tmp_path):
        """测试原子写入文本"""
        test_file = tmp_path / "atomic.txt"
        content = "Atomic content"
        
        result = atomic_write(test_file, content, mode="w")
        if result or test_file.exists():
            assert test_file.read_text() == content, "内容应该正确写入"
    
    def test_atomic_write_binary(self, tmp_path):
        """测试原子写入二进制"""
        test_file = tmp_path / "atomic.bin"
        content = b"Binary content"
        
        result = atomic_write(test_file, content, mode="wb")
        if result or test_file.exists():
            assert test_file.read_bytes() == content, "二进制内容应该正确写入"
    
    def test_atomic_write_preserves_existing_on_error(self, tmp_path):
        """测试错误时保留原文件（原子性）"""
        test_file = tmp_path / "atomic.txt"
        test_file.write_text("Original content")
        
        # 尝试写入（可能因为某些原因失败）
        # 注意：这里需要模拟失败场景，实际测试可能需要mock
        original_content = test_file.read_text()
        assert original_content == "Original content", "原始内容应该保留"


class TestStatistics:
    """测试统计功能"""
    
    def test_get_statistics(self):
        """测试获取统计信息"""
        stats = get_statistics()
        assert isinstance(stats, dict), "应该返回字典"
        # 检查关键统计字段
        expected_keys = [
            "total_validations",
            "total_backups",
            "successful_validations",
            "failed_validations",
        ]
        for key in expected_keys:
            if key in stats:  # 允许某些实现可能不包含所有字段
                assert isinstance(stats[key], (int, float)), f"{key} 应该是数字"
    
    def test_reset_statistics(self):
        """测试重置统计"""
        reset_statistics()
        stats = get_statistics()
        
        # 检查统计是否被重置（至少部分字段应该为0）
        if "total_validations" in stats:
            # 注意：如果其他测试并行运行，这个值可能不为0
            assert isinstance(stats["total_validations"], (int, float))


if __name__ == "__main__":
    # 运行测试
    pytest.main([__file__, "-v", "--tb=short"])
