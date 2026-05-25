"""
VLM 自定义异常类
提供更好的错误处理和调试信息
"""


class VLMError(Exception):
    """VLM 基础异常类"""
    pass


class ModelLoadError(VLMError):
    """模型加载异常"""
    
    def __init__(self, model_path: str, original_error: Exception):
        self.model_path = model_path
        self.original_error = original_error
        message = f"加载模型失败: {model_path}\n原因: {str(original_error)}"
        super().__init__(message)


class AnalysisError(VLMError):
    """图像分析异常"""
    
    def __init__(self, image_path: str, original_error: Exception):
        self.image_path = image_path
        self.original_error = original_error
        message = f"分析图像失败: {image_path}\n原因: {str(original_error)}"
        super().__init__(message)


class APIError(VLMError):
    """API 调用异常"""
    
    def __init__(self, api_type: str, original_error: Exception):
        self.api_type = api_type
        self.original_error = original_error
        message = f"{api_type} API 调用失败\n原因: {str(original_error)}"
        super().__init__(message)


class CacheError(VLMError):
    """缓存操作异常"""
    pass


class ConfigError(VLMError):
    """配置错误"""
    pass
