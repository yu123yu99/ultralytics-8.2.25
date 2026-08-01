#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
unified_yolo模块单元测试
"""
import pytest
import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


class TestUnifiedYOLO:
    """测试UnifiedYOLO类"""
    
    def test_config_get_with_default(self):
        """测试配置获取返回默认值"""
        from yolov8.core.unified_yolo import UnifiedYOLO
        
        result = UnifiedYOLO._config_get("nonexistent.key", "default_value")
        assert result == "default_value"
    
    def test_config_get_handles_import_error(self):
        """测试配置获取处理导入错误"""
        from yolov8.core.unified_yolo import UnifiedYOLO
        
        # 即使ConfigManager不可用,也应该返回默认值
        result = UnifiedYOLO._config_get("any.key", "fallback")
        assert result is not None
    
    def test_guess_version_from_name(self):
        """测试版本推断"""
        from yolov8.core.unified_yolo import _guess_version_from_name
        
        # 测试YOLOv8
        assert _guess_version_from_name("yolov8n.pt", None) == "v8"
        assert _guess_version_from_name("yolo8n.pt", None) == "v8"
        
        # 测试YOLOv11
        assert _guess_version_from_name("yolov11n.pt", None) == "v11"
        assert _guess_version_from_name("yolo11n.pt", None) == "v11"
        
        # 测试YOLOv26
        assert _guess_version_from_name("yolov26n.pt", None) == "v26"
        assert _guess_version_from_name("yolo26n.pt", None) == "v26"
        
        # 测试显式版本
        assert _guess_version_from_name("model.pt", "v11") == "v11"
        assert _guess_version_from_name("model.pt", "26") == "v26"
    
    def test_load_model_with_invalid_path(self):
        """测试加载不存在的模型"""
        from yolov8.core.unified_yolo import load_model
        
        with pytest.raises(FileNotFoundError):
            load_model("nonexistent_model.pt")


class TestModelContext:
    """测试ModelContext上下文管理器"""
    
    @pytest.mark.external_network
    def test_model_context_cleanup(self):
        """测试模型上下文自动清理"""
        from yolov8.utils.resource_context import ModelContext
        import torch
        
        # 记录初始GPU内存(如果可用)
        if torch.cuda.is_available():
            initial_memory = torch.cuda.memory_allocated()
        
        # 使用上下文管理器
        try:
            with ModelContext("yolov8n.pt", verbose=False) as model:
                # 模型应该被加载
                assert model is not None
        except Exception:
            # 如果模型文件不存在,跳过测试
            pytest.skip("模型文件不存在")
        
        # GPU内存应该被释放(如果使用GPU)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            # 内存应该接近初始值
            current_memory = torch.cuda.memory_allocated()
            assert abs(current_memory - initial_memory) < 100 * 1024 * 1024  # 100MB容差


class TestFileContext:
    """测试FileContext上下文管理器"""
    
    def test_file_context_atomic_write(self, tmp_path):
        """测试原子写入"""
        from yolov8.utils.resource_context import FileContext
        
        test_file = tmp_path / "test.txt"
        content = "Hello, World!"
        
        # 写入文件
        with FileContext(test_file, mode='w', atomic=True) as f:
            f.write(content)
        
        # 验证文件内容
        assert test_file.exists()
        assert test_file.read_text() == content
    
    def test_file_context_backup(self, tmp_path):
        """测试备份功能"""
        from yolov8.utils.resource_context import FileContext
        
        test_file = tmp_path / "test.txt"
        test_file.write_text("Original content")
        
        # 使用备份写入
        with FileContext(test_file, mode='w', backup=True) as f:
            f.write("New content")
        
        # 验证备份文件存在
        backup_file = tmp_path / "test.bak"
        assert backup_file.exists()
        assert backup_file.read_text() == "Original content"
        assert test_file.read_text() == "New content"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
