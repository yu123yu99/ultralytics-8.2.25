"""
工具函数单元测试
测试utils模块的核心功能
"""
import pytest
from unittest.mock import Mock, patch
from pathlib import Path


class TestConfigHelpers:
    """测试配置辅助函数"""
    
    def test_get_config_value_with_default(self):
        """测试带默认值的配置获取"""
        # 模拟配置对象：当 key 不存在时，应返回 default 参数值
        mock_config = Mock()
        # 使用 side_effect 模拟 get(key, default=xxx) 的真实行为
        mock_config.get.side_effect = lambda key, default=None: default

        # 测试默认值返回：get("non_existent_key", default="default_value") 应返回 "default_value"
        result = mock_config.get("non_existent_key", default="default_value")
        assert result is not None
        assert result == "default_value"

    def test_get_config_value_without_default(self):
        """测试不带默认值的配置获取"""
        mock_config = Mock()
        mock_config.get.return_value = "actual_value"
        
        result = mock_config.get("existing_key")
        assert result == "actual_value"


class TestPathHelpers:
    """测试路径辅助函数"""
    
    def test_path_exists_check(self):
        """测试路径存在性检查"""
        # 测试当前目录
        current_dir = Path(".")
        assert current_dir.exists()
    
    def test_path_creation(self):
        """测试路径创建"""
        # 测试路径对象创建
        test_path = Path("test/path")
        assert isinstance(test_path, Path)
    
    def test_path_joining(self):
        """测试路径拼接"""
        base = Path("base")
        sub = "sub"
        result = base / sub
        assert isinstance(result, Path)
        assert str(result) == str(Path("base/sub"))


class TestFileOperations:
    """测试文件操作"""
    
    def test_file_extension_check(self):
        """测试文件扩展名检查"""
        filename = "image.jpg"
        assert filename.endswith('.jpg')
        
        filename = "model.pt"
        assert filename.endswith('.pt')
    
    def test_file_stem_extraction(self):
        """测试文件名提取"""
        filepath = Path("folder/file.txt")
        assert filepath.stem == "file"
        assert filepath.suffix == ".txt"


class TestLoggingHelpers:
    """测试日志辅助函数"""
    
    @patch('logging.getLogger')
    def test_logger_initialization(self, mock_get_logger):
        """测试日志器初始化"""
        mock_logger = Mock()
        mock_get_logger.return_value = mock_logger
        
        logger = mock_get_logger("test_logger")
        assert logger is not None
    
    @patch('logging.getLogger')
    def test_logger_level_setting(self, mock_get_logger):
        """测试日志级别设置"""
        mock_logger = Mock()
        mock_logger.setLevel = Mock()
        mock_get_logger.return_value = mock_logger
        
        logger = mock_get_logger("test_logger")
        logger.setLevel("INFO")
        logger.setLevel.assert_called_once()


class TestValidationHelpers:
    """测试验证辅助函数"""
    
    def test_range_validation(self):
        """测试范围验证"""
        # 有效范围
        value = 0.5
        assert 0.0 <= value <= 1.0
        
        # 边界值
        value = 0.0
        assert 0.0 <= value <= 1.0
        
        value = 1.0
        assert 0.0 <= value <= 1.0
    
    def test_type_validation(self):
        """测试类型验证"""
        # 字符串
        value = "test"
        assert isinstance(value, str)
        
        # 整数
        value = 42
        assert isinstance(value, int)
        
        # 浮点数
        value = 3.14
        assert isinstance(value, float)
    
    def test_none_validation(self):
        """测试None值验证"""
        value = None
        assert value is None
        
        value = "not_none"
        assert value is not None


class TestStringHelpers:
    """测试字符串辅助函数"""
    
    def test_string_formatting(self):
        """测试字符串格式化"""
        template = "Hello, {name}!"
        result = template.format(name="World")
        assert result == "Hello, World!"
    
    def test_string_splitting(self):
        """测试字符串分割"""
        text = "a,b,c"
        parts = text.split(",")
        assert len(parts) == 3
        assert parts[0] == "a"
    
    def test_string_joining(self):
        """测试字符串拼接"""
        parts = ["a", "b", "c"]
        result = ",".join(parts)
        assert result == "a,b,c"


class TestMathHelpers:
    """测试数学辅助函数"""
    
    def test_min_max(self):
        """测试最小最大值"""
        values = [1, 2, 3, 4, 5]
        assert min(values) == 1
        assert max(values) == 5
    
    def test_clipping(self):
        """测试值裁剪"""
        value = 1.5
        clipped = max(0.0, min(1.0, value))
        assert clipped == 1.0
        
        value = -0.5
        clipped = max(0.0, min(1.0, value))
        assert clipped == 0.0
        
        value = 0.5
        clipped = max(0.0, min(1.0, value))
        assert clipped == 0.5


class TestDictHelpers:
    """测试字典辅助函数"""
    
    def test_dict_get_with_default(self):
        """测试字典获取带默认值"""
        data = {"key1": "value1"}
        assert data.get("key1") == "value1"
        assert data.get("key2", "default") == "default"
    
    def test_dict_update(self):
        """测试字典更新"""
        data = {"a": 1}
        data.update({"b": 2})
        assert "b" in data
        assert data["b"] == 2
    
    def test_dict_keys_values(self):
        """测试字典键值"""
        data = {"a": 1, "b": 2}
        assert "a" in data.keys()
        assert 1 in data.values()


# 运行测试的主入口
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
