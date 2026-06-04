#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for MultiCameraDetector batch inference and RTSPStreamManager integration."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from yolov8.core.multi_camera_detector import MultiCameraDetector


class TestMultiCameraDetector(unittest.TestCase):
    def test_batch_inference_and_stream_manager(self):
        # 1. 模拟 YOLO 模型
        mock_model = MagicMock()
        
        # 模拟模型 predict 方法返回的 yolov8 结果对象
        class MockResult:
            def __init__(self, boxes_len):
                self.boxes = [MagicMock()] * boxes_len

        # mock 预测：当输入两张图时，返回两个 MockResult
        def mock_predict(frames, conf, iou, verbose):
            return [MockResult(1), MockResult(2)]

        mock_model.predict = MagicMock(side_effect=mock_predict)

        # 2. 模拟 RTSPStreamManager
        mock_rtsp_manager = MagicMock()
        frame_a = np.zeros((100, 100, 3), dtype=np.uint8)
        frame_b = np.ones((100, 100, 3), dtype=np.uint8) * 255
        
        # 模拟 get_frame 返回不同相机的帧
        def mock_get_frame(channel_id):
            if channel_id == "0":
                return frame_a
            elif channel_id == "1":
                return frame_b
            return None

        mock_rtsp_manager.get_frame = MagicMock(side_effect=mock_get_frame)

        # 3. 使用 patch 拦截 ultralytics.YOLO 的导入，避免其初始化真正的权重
        with patch("ultralytics.YOLO") as mock_yolo_class:
            mock_yolo_class.return_value = mock_model
            detector = MultiCameraDetector(
                model_path="dummy_path.pt",
                camera_sources=["0", "1"],
                conf_threshold=0.25,
                iou_threshold=0.45,
                rtsp_manager=mock_rtsp_manager
            )
        
        # 4. 启动流
        detector.start()
        
        # 检查是否成功调用了 rtsp_manager 的 add_stream 和 start_stream
        self.assertEqual(mock_rtsp_manager.add_stream.call_count, 2)
        self.assertEqual(mock_rtsp_manager.start_stream.call_count, 2)

        # 5. 执行检测
        results = detector.detect_all()

        # 验证 predict 只被执行了一次（表示 Batch 推理成功合并了请求）
        mock_model.predict.assert_called_once()
        
        # 验证返回了两个通道的结果
        self.assertIn(0, results)
        self.assertIn(1, results)
        
        # 验证解包结果正确
        self.assertEqual(results[0]["num_detections"], 1)
        self.assertEqual(results[1]["num_detections"], 2)
        
        # 验证图像传递无误
        np.testing.assert_array_equal(results[0]["frame"], frame_a)
        np.testing.assert_array_equal(results[1]["frame"], frame_b)

        # 6. 停止流
        detector.stop()
        self.assertEqual(mock_rtsp_manager.stop_stream.call_count, 2)
        self.assertEqual(mock_rtsp_manager.remove_stream.call_count, 2)


if __name__ == "__main__":
    unittest.main()
