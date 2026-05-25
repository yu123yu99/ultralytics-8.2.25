#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
file工具模块单元测试
"""
import pytest
import sys
from pathlib import Path
import json

# 添加项目路径
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


class TestFileUtils:
    """测试文件工具函数"""
    
    def test_safe_json_load_success(self, tmp_path):
        """测试JSON加载成功"""
        from yolov8.utils.common.file import safe_json_load
        
        # 创建测试JSON文件
        test_file = tmp_path / "test.json"
        test_data = {"key": "value", "number": 42}
        test_file.write_text(json.dumps(test_data))
        
        # 加载JSON
        result = safe_json_load(test_file)
        assert result == test_data
    
    def test_safe_json_load_file_not_found(self, tmp_path):
        """测试JSON加载文件不存在"""
        from yolov8.utils.common.file import safe_json_load
        
        # 加载不存在的文件
        result = safe_json_load(tmp_path / "nonexistent.json", default={"default": True})
        assert result == {"default": True}
    
    def test_safe_json_load_invalid_json(self, tmp_path):
        """测试JSON加载无效JSON"""
        from yolov8.utils.common.file import safe_json_load
        
        # 创建无效JSON文件
        test_file = tmp_path / "invalid.json"
        test_file.write_text("{ invalid json }")
        
        # 加载应该返回默认值
        result = safe_json_load(test_file, default=None)
        assert result is None
    
    def test_safe_json_save(self, tmp_path):
        """测试JSON保存"""
        from yolov8.utils.common.file import safe_json_save
        
        test_file = tmp_path / "output.json"
        test_data = {"name": "test", "value": 123}
        
        # 保存JSON
        success = safe_json_save(test_data, test_file)
        assert success is True
        assert test_file.exists()
        
        # 验证内容
        loaded_data = json.loads(test_file.read_text())
        assert loaded_data == test_data
    
    def test_ensure_file_exists_success(self, tmp_path):
        """测试文件存在检查成功"""
        from yolov8.utils.common.file import ensure_file_exists
        
        # 创建测试文件
        test_file = tmp_path / "exists.txt"
        test_file.write_text("content")
        
        # 检查应该成功
        result = ensure_file_exists(test_file, raise_error=False)
        assert result is True
    
    def test_ensure_file_exists_failure(self, tmp_path):
        """测试文件不存在检查"""
        from yolov8.utils.common.file import ensure_file_exists
        
        # 检查不存在的文件
        result = ensure_file_exists(tmp_path / "nonexistent.txt", raise_error=False)
        assert result is False
    
    def test_ensure_file_exists_raises(self, tmp_path):
        """测试文件不存在抛出异常"""
        from yolov8.utils.common.file import ensure_file_exists
        
        # 应该抛出FileNotFoundError
        with pytest.raises(FileNotFoundError):
            ensure_file_exists(tmp_path / "nonexistent.txt", raise_error=True)
    
    def test_ensure_dir_exists_create(self, tmp_path):
        """测试目录创建"""
        from yolov8.utils.common.file import ensure_dir_exists
        
        test_dir = tmp_path / "new_dir" / "sub_dir"
        
        # 创建目录
        result = ensure_dir_exists(test_dir, create=True)
        assert result == test_dir
        assert test_dir.exists()
        assert test_dir.is_dir()
    
    def test_validate_model_path_success(self, tmp_path):
        """测试模型路径验证成功"""
        from yolov8.utils.common.file import validate_model_path
        
        # 创建测试模型文件
        test_model = tmp_path / "model.pt"
        test_model.write_bytes(b"fake model content")
        
        # 验证应该成功
        result = validate_model_path(test_model)
        assert result == test_model
    
    def test_validate_model_path_invalid_extension(self, tmp_path):
        """测试模型路径验证无效扩展名"""
        from yolov8.utils.common.file import validate_model_path
        
        # 创建无效扩展名的文件
        test_file = tmp_path / "model.txt"
        test_file.write_text("content")
        
        # 应该抛出ValueError
        with pytest.raises(ValueError, match="不支持的模型格式"):
            validate_model_path(test_file)
    
    def test_validate_model_path_empty_file(self, tmp_path):
        """测试模型路径验证空文件"""
        from yolov8.utils.common.file import validate_model_path
        
        # 创建空文件
        test_model = tmp_path / "empty.pt"
        test_model.touch()
        
        # 应该抛出ValueError
        with pytest.raises(ValueError, match="模型文件为空"):
            validate_model_path(test_model)
    
    def test_backup_file(self, tmp_path):
        """测试文件备份"""
        from yolov8.utils.common.file import backup_file
        
        # 创建测试文件
        test_file = tmp_path / "original.txt"
        test_file.write_text("original content")
        
        # 备份文件
        backup_path = backup_file(test_file)
        
        assert backup_path is not None
        assert backup_path.exists()
        assert backup_path.read_text() == "original content"
    
    def test_atomic_write(self, tmp_path):
        """测试原子写入"""
        from yolov8.utils.common.file import atomic_write
        
        test_file = tmp_path / "atomic.txt"
        content = "atomic content"
        
        # 原子写入
        success = atomic_write(test_file, content)
        
        assert success is True
        assert test_file.exists()
        assert test_file.read_text() == content


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
