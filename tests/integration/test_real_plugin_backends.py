from __future__ import annotations

import os
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("YOLOV8_RUN_REAL_PLUGIN_TESTS") != "1",
        reason="set YOLOV8_RUN_REAL_PLUGIN_TESTS=1 to run real plugin acceptance",
    ),
]


class _ConfigOverlay:
    def __init__(self, base, overrides):
        self._base = base
        self._overrides = dict(overrides)

    def get(self, key, default=None):
        return self._overrides.get(key, self._base.get(key, default))


def test_real_paddleocr_gpu_recognizes_synthetic_text():
    paddle = pytest.importorskip("paddle")
    pytest.importorskip("paddleocr")
    if not paddle.device.is_compiled_with_cuda():
        pytest.skip("Paddle is not compiled with CUDA support")

    from yolov8.plugins.ocr_engine import OCRPlugin
    from yolov8.utils.common.env_config import get_config_manager

    config = _ConfigOverlay(
        get_config_manager(),
        {
            "plugins.ocr.enabled": True,
            "plugins.ocr.lang": "en",
            "plugins.ocr.use_angle_cls": False,
            "plugins.ocr.use_gpu": True,
            "plugins.ocr.fallback_mode": "mock",
            "plugins.ocr.roi_classes": [],
            "plugins.ocr.conf_threshold": 0.5,
        },
    )
    image = np.full((160, 640, 3), 255, dtype=np.uint8)
    cv2.putText(
        image,
        "YOLO 2026",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.5,
        (0, 0, 0),
        5,
        cv2.LINE_AA,
    )
    plugin = OCRPlugin(config)
    try:
        plugin.start()
        results = plugin.recognize(
            image,
            [{"box": [0, 0, 639, 159], "class_name": "label"}],
        )
    finally:
        plugin.stop()

    assert results[0]["ocr_text"] == "YOLO 2026"
    assert results[0]["ocr_confidence"] >= 0.95


def test_real_mediapipe_hand_backend_processes_and_closes():
    pytest.importorskip("mediapipe")

    from yolov8.plugins.gesture_backends import MediaPipeTasksHandTracker
    from yolov8.utils.common.env_config import get_config_manager

    config = get_config_manager()
    tracker = MediaPipeTasksHandTracker(
        model_path=config.get("plugins.gesture.model_path"),
        max_num_hands=config.get("plugins.gesture.max_num_hands"),
        detection_confidence=config.get("plugins.gesture.sensitivity"),
        tracking_confidence=config.get("plugins.gesture.tracking_sensitivity"),
        model_url=config.get("plugins.gesture.model_url"),
        model_sha256=config.get("plugins.gesture.model_sha256"),
        auto_download=config.get("plugins.gesture.auto_download_model"),
        download_timeout_sec=config.get("plugins.gesture.download_timeout_sec"),
        download_chunk_bytes=config.get("plugins.gesture.download_chunk_bytes"),
    )
    try:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        first = tracker.process(frame)
        second = tracker.process(frame)
    finally:
        tracker.close()

    assert first.multi_hand_landmarks is None
    assert second.multi_hand_landmarks is None
    assert tracker._last_timestamp_ms > 0


def test_real_statistical_anomaly_backend_separates_uniform_and_noise():
    from yolov8.plugins.anomaly_detector import AnomalyDetectorPlugin

    settings = SimpleNamespace(
        enabled=True,
        backend="statistical",
        anomaly_threshold=0.2,
        roi_classes=[],
        vlm_prompt="inspect defects",
        statistical_method="contrast",
        model_path="",
    )
    config = SimpleNamespace(
        plugins=SimpleNamespace(anomaly_detector=settings),
        vlm=SimpleNamespace(backend="mock"),
    )
    plugin = AnomalyDetectorPlugin(config)
    try:
        plugin.start()
        uniform = np.full((256, 256, 3), 128, dtype=np.uint8)
        noise = np.random.default_rng(2026).integers(
            0,
            256,
            (256, 256, 3),
            dtype=np.uint8,
        )
        clean_result = plugin.detect(uniform)
        anomaly_result = plugin.detect(noise)
    finally:
        plugin.stop()

    assert clean_result["has_anomaly"] is False
    assert anomaly_result["has_anomaly"] is True
    assert anomaly_result["anomaly_score"] > clean_result["anomaly_score"]


def test_real_pyttsx3_backend_runs_silent_queue_and_stops():
    pytest.importorskip("pyttsx3")

    from yolov8.plugins.tts import TTSPlugin
    from yolov8.utils.common.env_config import get_config_manager

    config = _ConfigOverlay(
        get_config_manager(),
        {"plugins.tts.enabled": True},
    )
    plugin = TTSPlugin(config)
    try:
        plugin.start()
        assert plugin.is_running
        assert plugin.speak("") is True
    finally:
        plugin.stop()

    assert not plugin.is_running


def test_real_microphone_whisper_thread_opens_and_stops(monkeypatch):
    pytest.importorskip("pyaudio")
    pytest.importorskip("speech_recognition")
    pytest.importorskip("whisper")

    from PySide6.QtCore import QCoreApplication

    from yolov8.plugins.voice_assistant import VoiceAssistantPlugin
    from yolov8.utils.common.env_config import get_config_manager

    configured_index = os.environ.get("YOLOV8_REAL_PLUGIN_MICROPHONE_INDEX")
    microphone_index = None if configured_index is None else int(configured_index)
    config = _ConfigOverlay(
        get_config_manager(),
        {
            "plugins.voice_assistant.enabled": True,
            "plugins.voice_assistant.microphone_device_index": microphone_index,
            "plugins.voice_assistant.listen_timeout": 0.5,
            "plugins.voice_assistant.phrase_time_limit": 0.5,
            "plugins.voice_assistant.ambient_noise_duration": 0.2,
        },
    )
    monkeypatch.setenv("PYTHONIOENCODING", "utf-8")
    app = QCoreApplication.instance() or QCoreApplication([])
    plugin = VoiceAssistantPlugin(config)
    errors = []
    plugin.runtime_error.connect(errors.append)

    plugin.start()
    deadline = time.monotonic() + 12.0
    microphone_ready = False
    while time.monotonic() < deadline:
        app.processEvents()
        microphone_ready = (
            plugin._mic is not None and plugin._recognizer is not None
        )
        if microphone_ready or not plugin.isRunning():
            break
        time.sleep(0.05)
    plugin.stop()
    app.processEvents()

    assert microphone_ready, errors
    assert not errors
    assert not plugin.isRunning()
    assert not plugin.is_running
    assert plugin._mic is None
    assert plugin._recognizer is None
