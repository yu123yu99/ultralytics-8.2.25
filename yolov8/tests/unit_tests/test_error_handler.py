#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
错误处理单元测试
测试错误处理器的功能
"""
import unittest
import sys
from pathlib import Path
import logging

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from yolov8.utils.common.error_management import ErrorHandler, error_handler, safe_import


class TestErrorHandler(unittest.TestCase):
    """错误处理测试类"""
    
    def setUp(self):
        """测试前准备"""
        self.logger = logging.getLogger('test')
        self.logger.setLevel(logging.DEBUG)
    
    def test_handle_error_with_logger(self):
        """测试错误处理（带日志）"""
        error = ValueError("测试错误")
        
        # 不应该抛出异常，只是记录错误
        try:
            ErrorHandler.handle_error(
                error, self.logger, "测试上下文", exit_on_error=False
            )
        except SystemExit:
            self.fail("不应该退出程序")
    
    def test_handle_error_exit(self):
        """测试错误处理（退出程序）"""
        error = ValueError("测试错误")
        
        with self.assertRaises(SystemExit):
            ErrorHandler.handle_error(
                error, self.logger, "测试上下文", exit_on_error=True, exit_code=1
            )
    
    def test_safe_execute_success(self):
        """测试安全执行（成功）"""
        def test_func():
            return "success"
        
        result = ErrorHandler.safe_call(
            test_func
        )
        self.assertEqual(result, "success")
    
    def test_safe_execute_failure(self):
        """测试安全执行（失败）"""
        def test_func():
            raise ValueError("测试错误")
        
        result = ErrorHandler.safe_call(
            test_func
        )
        self.assertIsNone(result)
    
    def test_error_handler_decorator(self):
        """测试错误处理装饰器"""
        from yolov8.utils.common.error_management import EnhancedErrorHandler
        
        @EnhancedErrorHandler()
        def test_func():
            raise ValueError("测试严重错误")
        
        # EnhancedErrorHandler 在达到重试次数后会抛出异常或返回 fallback
        with self.assertRaises(ValueError):
            test_func()
    
    def test_safe_import_success(self):
        """测试安全导入（成功）"""
        result = safe_import('os')
        self.assertIsNotNone(result)
    
    def test_safe_import_failure(self):
        """测试安全导入（失败）"""
        result = safe_import('nonexistent_module_12345')
        self.assertIsNone(result)


if __name__ == '__main__':
    unittest.main()
