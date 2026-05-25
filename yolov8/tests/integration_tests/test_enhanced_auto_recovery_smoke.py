#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EnhancedAutoRecovery 轻量集成测试（smoke）
目标：验证自动恢复管理器可以分类错误并调用默认恢复策略，而不会抛出未处理异常。
"""

import unittest


class TestEnhancedAutoRecoverySmoke(unittest.TestCase):
    def test_recover_from_simple_error(self):
        from yolov8.utils.system.error_service import EnhancedAutoRecovery

        mgr = EnhancedAutoRecovery()

        def failing_fn():
            raise RuntimeError("out of memory")

        # 不关心具体策略结果，只要返回 RecoveryResult 且不抛出异常
        result = mgr.handle_with_auto_recovery(failing_fn)

        self.assertIsNotNone(result)
        self.assertIsInstance(result.success, bool)
        self.assertGreaterEqual(result.retry_count, 0)


if __name__ == "__main__":
    unittest.main()

