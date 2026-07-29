#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CompressionPipeline 失败场景与健壮性扩展测试
目标：
- 验证无效模型路径会立即抛出 FileNotFoundError；
- 为后续更多失败场景测试预留位置。
"""

import os
import stat
import tempfile
import unittest
from pathlib import Path


class TestCompressionPipelineFailureScenarios(unittest.TestCase):
    def test_invalid_model_path_raises_file_not_found(self):
        """无效模型路径应在构造阶段抛出 FileNotFoundError。"""
        from yolov8.optimization.compression_pipeline import CompressionPipeline

        with self.assertRaises(FileNotFoundError):
            CompressionPipeline(model_path="/non/existing/model.pt")

    def test_output_dir_not_writable_results_in_failure(self):
        """输出目录不可写时，run_pipeline 应该优雅失败并返回 success=False。"""
        from yolov8.optimization.compression_pipeline import CompressionPipeline

        with tempfile.TemporaryDirectory() as d:
            model_path = Path(d) / "dummy.pt"
            with open(model_path, "wb") as f:
                f.write(b"0")

            # 创建一个目录并移除写权限（在某些平台可能退化为普通失败，但不影响行为验证）
            bad_dir = Path(d) / "readonly"
            os.makedirs(bad_dir, exist_ok=True)
            try:
                os.chmod(bad_dir, stat.S_IREAD | stat.S_IEXEC)
            except Exception:
                # 如果权限修改失败，则直接返回，避免在奇怪环境下挂死测试
                return

            pipeline = CompressionPipeline(model_path=model_path)

            from unittest.mock import patch

            # 使用 mock 确保即使在 Windows 下也会返回权限错误，触发 success=False 逻辑
            with patch(
                "builtins.open", side_effect=PermissionError("Mock Permission Denied")
            ):
                result = pipeline.run_pipeline(output_dir=bad_dir)

            self.assertIsInstance(result, dict)
            # 在创建报告或写入时应该报错，并通过日志记录；这里只需确认标记为失败
            self.assertIn("success", result)
            self.assertFalse(result["success"])


if __name__ == "__main__":
    unittest.main()
