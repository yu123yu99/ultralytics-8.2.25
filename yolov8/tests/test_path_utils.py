#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试工具函数 - 路径处理模块
Tests for yolov8.utils.common.path module
"""
import pytest
import os
import sys
from pathlib import Path
from yolov8.utils.common.path import PathHelper
from yolov8.utils.common.env_config import get_config_manager


@pytest.fixture
def config_manager():
    """创建配置管理器实例"""
    return get_config_manager()


@pytest.fixture
def path_helper(config_manager):
    """创建PathHelper实例"""
    return PathHelper(config_manager)


class TestPathHelper:
    """测试PathHelper类"""
    
    def test_get_path_helper_singleton(self, path_helper):
        """测试PathHelper实例化"""
        assert path_helper is not None
        assert isinstance(path_helper, PathHelper)

    def test_project_root_exists(self, path_helper):
        """测试项目根目录存在"""
        # project_root 是属性，不是方法
        root = path_helper.project_root
        assert root is not None
        assert root.exists(), f"项目根目录不存在: {root}"
        assert root.is_dir(), "项目根目录不是目录"
    
    def test_model_dir_creation(self, path_helper):
        """测试模型目录"""
        model_dir = path_helper.get_model_dir()
        assert model_dir is not None
        assert isinstance(model_dir, Path)
    
    def test_data_root_creation(self, path_helper):
        """测试数据根目录"""
        data_root = path_helper.get_data_root(create=True)
        assert data_root is not None
        assert isinstance(data_root, Path)
    
    def test_images_dir_creation(self, path_helper):
        """测试图片目录"""
        images_dir = path_helper.get_images_dir(create=True)
        assert images_dir is not None
        assert images_dir.exists(), "图片目录创建失败"
    
    def test_log_root_creation(self, path_helper):
        """测试日志目录"""
        log_root = path_helper.get_log_root(create=True)
        assert log_root is not None
        assert log_root.exists(), "日志目录创建失败"
    
    def test_temp_root_creation(self, path_helper):
        """测试临时目录"""
        temp_root = path_helper.get_temp_root(create=True)
        assert temp_root is not None
        assert temp_root.exists(), "临时目录创建失败"
    
    def test_ensure_directory_exists(self, path_helper, tmp_path):
        """测试确保目录存在功能"""
        test_dir = tmp_path / "test_ensure_dir"
        result = path_helper.ensure_directory_exists(test_dir)
        assert result.exists(), "目录未成功创建"
        assert result.is_dir(), "创建的不是目录"
    
    def test_ensure_nested_directory(self, path_helper, tmp_path):
        """测试创建嵌套目录"""
        nested_dir = tmp_path / "level1" / "level2" / "level3"
        result = path_helper.ensure_directory_exists(nested_dir)
        assert result.exists(), "嵌套目录未成功创建"
        assert result.is_dir()
    
    def test_ensure_existing_directory(self, path_helper, tmp_path):
        """测试确保已存在的目录（应该不报错）"""
        test_dir = tmp_path / "existing_dir"
        test_dir.mkdir()
        # 再次创建应该不报错
        result = path_helper.ensure_directory_exists(test_dir)
        assert result.exists()
    
    def test_validate_path_safe(self, path_helper, tmp_path):
        """测试路径安全性验证 - 安全路径"""
        safe_path = tmp_path / "safe" / "file.txt"
        is_safe, msg = path_helper.validate_path(safe_path, tmp_path)
        assert is_safe is True, f"安全路径被错误标记为不安全: {msg}"
    
    def test_validate_path_dangerous(self, path_helper, tmp_path):
        """测试路径安全性验证 - 危险路径"""
        # 路径遍历攻击应该被阻止
        dangerous_path = tmp_path.parent / "etc" / "passwd"
        is_safe, msg = path_helper.validate_path(dangerous_path, tmp_path)
        assert is_safe is False, "危险路径未被检测"
    
    def test_safe_path_join(self, path_helper):
        """测试安全路径拼接"""
        # 正常拼接
        result = path_helper.safe_path_join("sub1", "sub2", "file.txt")
        assert "sub1" in str(result)
        assert "sub2" in str(result)
        
        # 应该防止路径遍历（".." 会被清理）
        result = path_helper.safe_path_join("..", "etc", "passwd")
        # ".." 应该被移除
        assert ".." not in str(result)
    
    def test_resolve_model_path(self, path_helper, tmp_path):
        """测试解析模型路径"""
        model_path = tmp_path / "model.pt"
        model_path.touch()
        resolved = path_helper.resolve_model_path(model_path)
        assert resolved is not None
        assert isinstance(resolved, Path)
    
    def test_resolve_output_path(self, path_helper, tmp_path):
        """测试解析输出路径"""
        output_path = tmp_path / "output"
        resolved = path_helper.resolve_output_path(output_path, create=True)
        assert resolved.exists()
        assert resolved.is_dir()
    
    def test_resolve_data_path(self, path_helper, tmp_path):
        """测试解析数据路径"""
        data_path = tmp_path / "data"
        resolved = path_helper.resolve_data_path(data_path, create=True)
        assert resolved.exists()
        assert resolved.is_dir()
    
    def test_get_available_path(self, path_helper, tmp_path):
        """测试获取可用路径（自动添加序号）"""
        base_file = tmp_path / "test.txt"
        base_file.touch()
        
        # 应该返回 test_1.txt
        available = path_helper.get_available_path(base_file)
        assert available != base_file
        assert not available.exists()
        assert "_1" in available.stem
    
    def test_ensure_directories(self, path_helper):
        """测试批量确保目录存在"""
        created = path_helper.ensure_directories(["data", "output", "log"])
        assert "data_root" in created
        assert "output_root" in created
        assert "log_root" in created


class TestPathOperations:
    """测试路径操作功能"""
    
    def test_temp_directory_creation(self, tmp_path, path_helper):
        """测试临时目录创建"""
        temp_dir = path_helper.get_temp_root(create=True)
        assert temp_dir.exists(), "临时目录未创建"
        assert temp_dir.is_dir(), "应该是目录"
    
    def test_safe_path_join_basic(self, path_helper):
        """测试安全路径拼接 - 基本功能"""
        result = path_helper.safe_path_join("sub1", "sub2")
        assert "sub1" in str(result) and "sub2" in str(result)


if __name__ == "__main__":
    # 运行测试
    pytest.main([__file__, "-v", "--tb=short"])
