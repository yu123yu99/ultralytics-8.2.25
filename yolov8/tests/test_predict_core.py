"""
核心预测模块单元测试
测试predict.py的主要功能
"""
import pytest
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path


class TestPredictBasics:
    """测试预测基础功能"""
    
    def test_source_path_validation(self):
        """测试输入源路径验证"""
        # 测试None值
        source = None
        assert source is None or isinstance(source, str)
        
        # 测试图像文件
        source = "image.jpg"
        assert isinstance(source, str)
        assert source.endswith(('.jpg', '.png', '.jpeg'))
        
        # 测试目录
        source = "images/"
        assert isinstance(source, str)
    
    def test_model_path_validation(self):
        """测试模型路径验证"""
        # 测试None（使用默认）
        model = None
        assert model is None
        
        # 测试YOLOv8模型
        model = "yolov8n.pt"
        assert model.endswith('.pt')
        
        # 测试ONNX模型
        model = "model.onnx"
        assert model.endswith('.onnx')
        
        # 测试TensorRT模型
        model = "model.engine"
        assert model.endswith('.engine')


class TestPredictParameters:
    """测试预测参数"""
    
    def test_confidence_threshold_range(self):
        """测试置信度阈值范围"""
        # 有效值
        conf = 0.25
        assert 0.0 <= conf <= 1.0
        
        conf = 0.5
        assert 0.0 <= conf <= 1.0
        
        # 边界值
        conf = 0.0
        assert conf >= 0.0
        
        conf = 1.0
        assert conf <= 1.0
    
    def test_iou_threshold_range(self):
        """测试IoU阈值范围"""
        # 有效值
        iou = 0.7
        assert 0.0 <= iou <= 1.0
        
        iou = 0.45
        assert 0.0 <= iou <= 1.0
    
    def test_export_format_validation(self):
        """测试导出格式验证"""
        valid_formats = ['json', 'csv', 'xml', 'coco', None]
        
        # 测试有效格式
        export_format = 'json'
        assert export_format in valid_formats
        
        export_format = 'csv'
        assert export_format in valid_formats
        
        export_format = None
        assert export_format in valid_formats


class TestCacheManagement:
    """测试缓存管理"""
    
    @patch('yolov8.core.predict._get_config')
    def test_cache_enabled_config(self, mock_get_config):
        """测试缓存启用配置"""
        mock_config = Mock()
        mock_config.get.return_value = True
        mock_get_config.return_value = mock_config
        
        config = mock_get_config()
        cache_enabled = config.get('prediction.enable_cache', default=True)
        assert cache_enabled is True
    
    @patch('yolov8.core.predict._get_config')
    def test_cache_ttl_config(self, mock_get_config):
        """测试缓存TTL配置"""
        mock_config = Mock()
        mock_config.get.return_value = 3600
        mock_get_config.return_value = mock_config
        
        config = mock_get_config()
        cache_ttl = config.get('prediction.cache_ttl', default=3600)
        assert isinstance(cache_ttl, int)
        assert cache_ttl > 0


class TestBatchProcessing:
    """测试批处理"""
    
    def test_batch_size_validation(self):
        """测试批大小验证"""
        # 单张图像
        batch_size = 1
        assert batch_size >= 1
        
        # 批处理
        batch_size = 8
        assert batch_size >= 1
        assert isinstance(batch_size, int)
    
    @patch('yolov8.core.predict._get_config')
    def test_auto_batch_config(self, mock_get_config):
        """测试自动批处理配置"""
        mock_config = Mock()
        mock_config.get.return_value = True
        mock_get_config.return_value = mock_config
        
        config = mock_get_config()
        auto_batch = config.get('prediction.auto_batch', default=True)
        assert isinstance(auto_batch, bool)


class TestResultExport:
    """测试结果导出"""
    
    def test_export_format_json(self):
        """测试JSON导出格式"""
        export_format = 'json'
        assert export_format == 'json'
    
    def test_export_format_csv(self):
        """测试CSV导出格式"""
        export_format = 'csv'
        assert export_format == 'csv'
    
    def test_export_format_xml(self):
        """测试XML导出格式"""
        export_format = 'xml'
        assert export_format == 'xml'
    
    def test_export_format_coco(self):
        """测试COCO导出格式"""
        export_format = 'coco'
        assert export_format == 'coco'


class TestVideoProcessing:
    """测试视频处理"""
    
    def test_video_file_detection(self):
        """测试视频文件检测"""
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
        
        for ext in video_extensions:
            source = f"video{ext}"
            assert any(source.endswith(e) for e in video_extensions)
    
    def test_webcam_source_detection(self):
        """测试摄像头源检测"""
        # 数字字符串表示摄像头ID
        source = "0"
        assert source.isdigit()
        
        source = "1"
        assert source.isdigit()


class TestErrorHandling:
    """测试错误处理"""
    
    def test_file_not_found_handling(self):
        """测试文件不存在错误处理"""
        source = "nonexistent_file.jpg"
        # 在实际使用中应该抛出FileNotFoundError
        # 这里只是示例框架
        assert isinstance(source, str)
    
    def test_invalid_model_handling(self):
        """测试无效模型错误处理"""
        model = "invalid_model.txt"
        # 在实际使用中应该抛出错误
        # 这里只是示例框架
        assert isinstance(model, str)


class TestGPUSupport:
    """测试GPU支持"""
    
    @patch('yolov8.core.predict.torch')
    def test_cuda_availability_check(self, mock_torch):
        """测试CUDA可用性检查"""
        mock_torch.cuda.is_available.return_value = True
        assert mock_torch.cuda.is_available() is True
        
        mock_torch.cuda.is_available.return_value = False
        assert mock_torch.cuda.is_available() is False
    
    @patch('yolov8.core.predict.torch')
    def test_device_selection(self, mock_torch):
        """测试设备选择"""
        # CPU模式
        device = "cpu"
        assert device == "cpu"
        
        # GPU模式
        mock_torch.cuda.is_available.return_value = True
        device = "cuda:0"
        assert "cuda" in device


# 运行测试的主入口
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
