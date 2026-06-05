import sys
from unittest.mock import MagicMock, patch
import pytest

def test_voice_assistant_defensive_pyqt_imports():
    # 测试在无法导入 PyQt6 的情况下，voice_assistant.py 仍可以被 import 并实例化
    # 通过拦截 sys.modules，模拟 PyQt6 不存在的情况
    with patch.dict("sys.modules", {"PyQt6": None, "PyQt6.QtCore": None}):
        # 重新导入 voice_assistant 模块以测试其在 import 阶段的防御
        if "yolov8.plugins.voice_assistant" in sys.modules:
            del sys.modules["yolov8.plugins.voice_assistant"]
            
        from yolov8.plugins.voice_assistant import VoiceAssistantPlugin, QThread
        
        # 验证此时 QThread 使用了我们的垫片类（不是 None）
        assert QThread is not None
        
        # 实例化插件，验证即使在没有 PyQt6 的环境下，其 __init__ 也不会崩溃
        assistant = VoiceAssistantPlugin()
        assert assistant is not None
        assert assistant.is_running is False

def test_plugins_defensive_cfg_loading():
    # 测试三大主要插件（TTS, VoiceAssistant, GestureEngine）在构造函数不传入 cfg 时的防崩溃自愈设计
    from yolov8.plugins.tts import TTSPlugin
    from yolov8.plugins.voice_assistant import VoiceAssistantPlugin
    from yolov8.plugins.gesture_engine import GestureEngine, GesturePlugin
    
    mock_cm = MagicMock()
    mock_cm.get.side_effect = lambda key, default=None: {
        "plugins.tts.enabled": False,
        "plugins.voice_assistant.enabled": False,
        "plugins.gesture.enabled": False,
    }.get(key, default)
    
    with patch("yolov8.utils.common.env_config.get_config_manager", return_value=mock_cm):
        # 1. 验证 TTSPlugin
        tts = TTSPlugin(cfg=None)
        assert tts is not None
        assert tts.is_running is False
        
        # 2. 验证 VoiceAssistantPlugin
        assistant = VoiceAssistantPlugin(cfg=None)
        assert assistant is not None
        assert assistant.is_running is False
        
        # 3. 验证 GestureEngine
        gesture = GestureEngine(cfg=None)
        assert gesture is not None
        assert gesture.is_running is False
        
        # 4. 验证 GesturePlugin 别名一致性
        assert GesturePlugin is GestureEngine
