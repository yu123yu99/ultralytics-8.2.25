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

from yolov8.core.multi_camera_detector import CameraStream, MultiCameraDetector


class TestMultiCameraDetector(unittest.TestCase):
    def test_camera_stream_only_returns_new_source_frames_and_accepts_new_session(self):
        frame = np.zeros((12, 16, 3), dtype=np.uint8)

        class PacketManager:
            def __init__(self):
                self.packets = [
                    (frame, "session-a", 1, 1.0),
                    (frame, "session-a", 1, 1.0),
                    (frame, "session-a", 2, 1.1),
                    (frame, "session-b", 1, 2.0),
                ]

            def get_frame_packet(self, _channel_id):
                return self.packets.pop(0)

        stream = CameraStream(
            source="rtsp://camera",
            camera_id=0,
            model=object(),
            rtsp_manager=PacketManager(),
        )
        stream.is_running = True

        self.assertTrue(stream.read_frame()[0])
        self.assertFalse(stream.read_frame()[0])
        self.assertTrue(stream.read_frame()[0])
        self.assertEqual(stream.frame_count, 2)
        self.assertTrue(stream.read_frame()[0])
        self.assertEqual(stream.frame_count, 1)

    def test_batch_inference_and_stream_manager(self):
        mock_model = MagicMock()

        class MockResult:
            def __init__(self, boxes_len):
                self.boxes = [MagicMock()] * boxes_len

        def mock_predict(frames, conf, iou, verbose):
            return [MockResult(1), MockResult(2)]

        mock_model.predict = MagicMock(side_effect=mock_predict)

        frame_a = np.zeros((100, 100, 3), dtype=np.uint8)
        frame_b = np.ones((100, 100, 3), dtype=np.uint8) * 255

        class FakeEngine:
            model = mock_model

            def predict_raw(self, frames, **kwargs):
                return self.model.predict(frames, **kwargs)

        class FakeRTSPManager:
            def __init__(self):
                self.add_stream = MagicMock()
                self.start_stream = MagicMock(return_value=True)
                self.remove_stream = MagicMock(return_value=True)
                self.get_frame = MagicMock(
                    side_effect=lambda channel_id: (
                        frame_a if channel_id == "0" else frame_b
                    )
                )

        mock_rtsp_manager = FakeRTSPManager()
        detector = MultiCameraDetector(
            model_path="dummy_path.pt",
            camera_sources=["0", "1"],
            conf_threshold=0.25,
            iou_threshold=0.45,
            rtsp_manager=mock_rtsp_manager,
            inference_engine=FakeEngine(),
        )

        detector.start()

        self.assertEqual(mock_rtsp_manager.add_stream.call_count, 2)
        self.assertEqual(mock_rtsp_manager.start_stream.call_count, 2)

        results = detector.detect_all()

        mock_model.predict.assert_called_once()
        self.assertIn(0, results)
        self.assertIn(1, results)
        self.assertEqual(results[0]["num_detections"], 1)
        self.assertEqual(results[1]["num_detections"], 2)
        np.testing.assert_array_equal(results[0]["frame"], frame_a)
        np.testing.assert_array_equal(results[1]["frame"], frame_b)

        detector.stop()
        self.assertEqual(mock_rtsp_manager.remove_stream.call_count, 2)

    def test_start_failure_rolls_back_already_started_streams(self):
        mock_manager = MagicMock()
        mock_manager.start_stream.side_effect = [True, False]

        class FakeEngine:
            model = object()

            def predict_raw(self, *_args, **_kwargs):
                return []

        detector = MultiCameraDetector(
            model_path="dummy_path.pt",
            camera_sources=["0", "1"],
            rtsp_manager=mock_manager,
            inference_engine=FakeEngine(),
        )

        with self.assertRaises(RuntimeError):
            detector.start()

        self.assertFalse(detector.is_running)
        self.assertTrue(
            all(not stream.is_running for stream in detector.camera_streams)
        )
        self.assertEqual(mock_manager.remove_stream.call_count, 2)

    def test_waiting_for_a_new_frame_is_not_counted_as_an_error(self):
        class FakeEngine:
            model = object()

            def predict_raw(self, *_args, **_kwargs):
                raise AssertionError("inference must not run without a new frame")

        class EmptyPacketManager:
            def get_frame_packet(self, _channel_id):
                return None

        detector = MultiCameraDetector(
            model_path="dummy_path.pt",
            camera_sources=["0"],
            rtsp_manager=EmptyPacketManager(),
            inference_engine=FakeEngine(),
        )
        detector.camera_streams[0].is_running = True

        self.assertEqual(detector.detect_all(), {})
        self.assertEqual(detector.stats["error_count"], 0)
        self.assertEqual(detector.stats["total_frames"], 0)
        self.assertEqual(list(detector.stats["fps_history"]), [])

    def test_close_releases_detector_owned_engine(self):
        class FakeEngine:
            def __init__(self, config):
                self.config = config
                self.model = object()
                self.released = False

            def load_model(self, model_path):
                return None

            def predict_raw(self, *_args, **_kwargs):
                return []

            def release(self):
                self.released = True

        with patch(
            "yolov8.core.inference.inference_engine.InferenceEngine",
            FakeEngine,
        ):
            detector = MultiCameraDetector(
                model_path="dummy_path.pt",
                camera_sources=["0"],
            )

        engine = detector.engine
        detector.close()

        self.assertTrue(engine.released)


if __name__ == "__main__":
    unittest.main()
