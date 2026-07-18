#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手势识别与语音助手交互插件联合集成冒烟测试
"""
import sys
import time
from unittest.mock import MagicMock, patch

# ── 动态伪装与 Mock 垫片装载 ───────────────────────────────────────────────────

# 声明全局变量以供测试用例中引用
mock_mp = None
mock_cv2 = None
mock_sr = None
mock_recognizer = None
mock_mic = None

GestureEngine = None
VoiceAssistantPlugin = None

_original_modules = {}

def setup_module(module):
    global mock_mp, mock_cv2, mock_sr, mock_recognizer, mock_mic
    global GestureEngine, VoiceAssistantPlugin
    
    # 备份原有模块以防污染
    _original_modules['cv2'] = sys.modules.get('cv2')
    _original_modules['mediapipe'] = sys.modules.get('mediapipe')
    _original_modules['speech_recognition'] = sys.modules.get('speech_recognition')
    _original_modules['pyaudio'] = sys.modules.get('pyaudio')
    _original_modules['whisper'] = sys.modules.get('whisper')

    # 1. 伪装 mediapipe
    mock_mp = MagicMock()
    sys.modules['mediapipe'] = mock_mp

    # 2. 伪装 cv2
    mock_cv2 = MagicMock()
    mock_cv2.VideoCapture.return_value.isOpened.return_value = True
    mock_cv2.VideoCapture.return_value.read.return_value = (True, "fake-frame")
    sys.modules['cv2'] = mock_cv2

    # 3. 伪装 speech_recognition
    mock_sr = MagicMock()
    mock_recognizer = MagicMock()
    mock_mic = MagicMock()
    mock_sr.Recognizer.return_value = mock_recognizer
    mock_sr.Microphone.return_value = mock_mic
    sys.modules['speech_recognition'] = mock_sr
    sys.modules['pyaudio'] = MagicMock()
    sys.modules['whisper'] = MagicMock()
    sys.modules['whisper'].load_model.return_value.transcribe.return_value = {"text": "小牛启动"}

    # 现在安全导入我们的插件
    from yolov8.plugins.gesture_engine import GestureEngine as GE
    from yolov8.plugins.voice_assistant import VoiceAssistantPlugin as VA
    GestureEngine = GE
    VoiceAssistantPlugin = VA

def teardown_module(module):
    # 彻底恢复原有模块，清除污染
    for name, orig in _original_modules.items():
        if orig is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = orig

# ── 兼容性信号连接辅助函数 ──────────────────────────────────────────────────────

def safe_connect(signal, cb):
    """
    通用信号槽绑定。
    若是真实的 Qt 信号，注入 DirectConnection 机制以在 Headless 环境下实现跨线程同步触发槽；
    若是无 Qt 环境下的降级信号，使用常规单参 connect。
    """
    try:
        from PySide6.QtCore import Qt
        signal.connect(cb, Qt.ConnectionType.DirectConnection)
    except Exception:
        signal.connect(cb)

# ── 仿真测试用例 ──────────────────────────────────────────────────────────────

class DummyConfig:
    def __init__(self, values=None):
        self.values = values or {}

    def get(self, key, default=None):
        return self.values.get(key, default)

def test_gesture_engine_debounce_and_signals():
    # 模拟配置：启用手势引擎，防抖设定为 3 帧
    config = DummyConfig({
        "plugins.gesture.enabled": True,
        "plugins.gesture.camera_index": 0,
        "plugins.gesture.model_path": "yolov8/weights/hand_landmarker.task",
        "plugins.gesture.model_url": "https://example.test/hand_landmarker.task",
        "plugins.gesture.model_sha256": "test-sha256",
        "plugins.gesture.auto_download_model": False,
        "plugins.gesture.download_timeout_sec": 10.0,
        "plugins.gesture.download_chunk_bytes": 1024,
        "plugins.gesture.max_num_hands": 1,
        "plugins.gesture.sensitivity": 0.7,
        "plugins.gesture.tracking_sensitivity": 0.5,
        "plugins.gesture.debounce_frames": 3,
        "plugins.gesture.thread_sleep_ms": 5,
        "plugins.gesture.stop_timeout_ms": 3000,
        "plugins.gesture.gesture_map": {"thumbs_up": "tts_action"}
    })
    
    engine = GestureEngine(cfg=config)
    
    # 模拟前 2 帧返回 None，后 3 帧返回 thumbs_up 触发防抖
    recognize_returns = [None, None, "thumbs_up", "thumbs_up", "thumbs_up", "thumbs_up"]
    call_idx = 0
    
    def mock_recognize(frame, hands):
        nonlocal call_idx
        if call_idx < len(recognize_returns):
            res = recognize_returns[call_idx]
            call_idx += 1
            return res
        return None
        
    engine._recognize = mock_recognize
    
    detected_gestures = []
    triggered_actions = []
    
    safe_connect(engine.gesture_detected, lambda g: detected_gestures.append(g))
    safe_connect(engine.action_triggered, lambda a: triggered_actions.append(a))
    
    with patch("yolov8.plugins.gesture_engine.MediaPipeTasksHandTracker", return_value=MagicMock()):
        # 开启线程
        engine.start()
        assert engine.is_running is True

        # 稍微给线程主循环一些切片时间以完成循环
        time.sleep(0.3)

        # 关闭线程
        engine.stop()
    assert engine.is_running is False
    
    # 验证信号已被正确发射且防抖判定成功
    assert "thumbs_up" in detected_gestures
    assert "tts_action" in triggered_actions


def test_gesture_engine_resets_running_state_when_camera_open_fails():
    config = DummyConfig({
        "plugins.gesture.enabled": True,
        "plugins.gesture.camera_index": 7,
        "plugins.gesture.model_path": "yolov8/weights/hand_landmarker.task",
        "plugins.gesture.model_url": "https://example.test/hand_landmarker.task",
        "plugins.gesture.model_sha256": "test-sha256",
        "plugins.gesture.auto_download_model": False,
        "plugins.gesture.download_timeout_sec": 10.0,
        "plugins.gesture.download_chunk_bytes": 1024,
        "plugins.gesture.max_num_hands": 1,
        "plugins.gesture.sensitivity": 0.7,
        "plugins.gesture.tracking_sensitivity": 0.5,
        "plugins.gesture.debounce_frames": 5,
        "plugins.gesture.thread_sleep_ms": 5,
        "plugins.gesture.gesture_map": {},
        "plugins.gesture.stop_timeout_ms": 3000,
    })
    mock_cv2.VideoCapture.return_value.isOpened.return_value = False
    engine = GestureEngine(cfg=config)

    try:
        engine.start()
        assert engine.wait(1000) is True
        assert engine.is_running is False
        mock_cv2.VideoCapture.return_value.release.assert_called()
    finally:
        mock_cv2.VideoCapture.return_value.isOpened.return_value = True


def test_voice_assistant_listen_timeout_and_wake_signals():
    # 模拟配置：启用语音助手，唤醒词为“小牛”
    config = DummyConfig({
        "plugins.voice_assistant.enabled": True,
        "plugins.voice_assistant.wake_word": "小牛",
        "plugins.voice_assistant.listen_timeout": 0.05,
        "plugins.voice_assistant.phrase_time_limit": 0.1,
        "plugins.voice_assistant.asr_backend": "whisper",
        "plugins.voice_assistant.languages.google": "zh-CN",
        "plugins.voice_assistant.languages.sphinx": "en-US",
        "plugins.voice_assistant.languages.whisper": "chinese",
        "plugins.voice_assistant.whisper_model": "base",
        "plugins.voice_assistant.whisper_device": "auto",
        "plugins.voice_assistant.ambient_noise_duration": 0.01,
        "plugins.voice_assistant.stop_timeout_ms": 3000,
    })
    
    assistant = VoiceAssistantPlugin(cfg=config)
    
    # 模拟 SpeechRecognition 的异常类以防 C 库调用错误
    mock_sr.WaitTimeoutError = Exception
    mock_sr.UnknownValueError = Exception
    
    # 强制 _recognizer.listen 只被调用 1 次，随后抛出超时错误以防死循环
    listen_called = False
    fake_audio = MagicMock()
    fake_audio.get_raw_data.return_value = b"\x00\x00" * 160
    def mock_listen(source, timeout, phrase_time_limit):
        nonlocal listen_called
        if not listen_called:
            listen_called = True
            return fake_audio
        raise Exception("Timeout-Exit")
        
    mock_recognizer.listen = mock_listen
    
    woken_signals = 0
    recognized_commands = []
    
    safe_connect(assistant.assistant_woken, lambda: nonlocal_inc())
    safe_connect(assistant.command_recognized, lambda c: recognized_commands.append(c))
    
    def nonlocal_inc():
        nonlocal woken_signals
        woken_signals += 1
        
    # 开启语音助手监听
    assistant.start()
    
    # 给线程充足的时间触发监听、ASR 翻译和信号派发
    time.sleep(0.3)
    assistant.stop()
    
    # 验证是否成功检测到唤醒词并拆解发出语音指令
    assert woken_signals >= 1
    assert "启动" in recognized_commands
