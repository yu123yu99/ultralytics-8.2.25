import importlib
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


VOICE_MODULE = "yolov8.plugins.voice_assistant"


class DummyConfig:
    def __init__(self, **overrides):
        self.values = {
            "plugins.voice_assistant.enabled": False,
            "plugins.voice_assistant.wake_word": "小牛",
            "plugins.voice_assistant.asr_backend": "whisper",
            "plugins.voice_assistant.listen_timeout": 2.0,
            "plugins.voice_assistant.phrase_time_limit": 5.0,
            "plugins.voice_assistant.languages.google": "zh-CN",
            "plugins.voice_assistant.languages.sphinx": "en-US",
            "plugins.voice_assistant.languages.whisper": "chinese",
            "plugins.voice_assistant.whisper_model": "base",
            "plugins.voice_assistant.whisper_device": "auto",
            "plugins.voice_assistant.ambient_noise_duration": 1.0,
            "plugins.voice_assistant.stop_timeout_ms": 3000,
            "plugins.voice_assistant.microphone_device_index": None,
        }
        self.values.update(
            {
                key if key.startswith("plugins.voice_assistant.") else f"plugins.voice_assistant.{key}": value
                for key, value in overrides.items()
            }
        )

    def get(self, key, default=None):
        return self.values.get(key, default)


def test_voice_assistant_defensive_pyside_imports():
    plugins_package = importlib.import_module("yolov8.plugins")
    original_module = sys.modules.pop(VOICE_MODULE, None)
    original_attribute = getattr(plugins_package, "voice_assistant", None)
    try:
        with patch.dict("sys.modules", {"PySide6": None, "PySide6.QtCore": None}):
            module = importlib.import_module(VOICE_MODULE)
            assert module.PYSIDE_AVAILABLE is False

            first = module.VoiceAssistantPlugin(cfg=DummyConfig())
            second = module.VoiceAssistantPlugin(cfg=DummyConfig())
            received = []
            first.command_recognized.connect(received.append)

            second.command_recognized.emit("不应串线")
            first.command_recognized.emit("启动")

            assert received == ["启动"]
            assert first.is_running is False
            assert first.wait(1) is True

            class RestartableWorker(module.QThread):
                def __init__(self):
                    super().__init__()
                    self.run_count = 0

                def run(self):
                    self.run_count += 1

            worker = RestartableWorker()
            worker.start()
            assert worker.wait(1000) is True
            worker.start()
            assert worker.wait(1000) is True
            assert worker.run_count == 2
    finally:
        sys.modules.pop(VOICE_MODULE, None)
        if original_module is not None:
            sys.modules[VOICE_MODULE] = original_module
        if original_attribute is not None:
            setattr(plugins_package, "voice_assistant", original_attribute)
        elif hasattr(plugins_package, "voice_assistant"):
            delattr(plugins_package, "voice_assistant")


def test_voice_assistant_uses_pyside6_and_exposes_intent_signal():
    module = importlib.import_module(VOICE_MODULE)
    assert module.PYSIDE_AVAILABLE is True
    assert module.QThread.__module__.startswith("PySide6")

    assistant = module.VoiceAssistantPlugin(cfg=DummyConfig())
    received = []
    assistant.intent_signal.connect(received.append)
    assistant.command_recognized.emit("停止")

    assert received == ["停止"]


def test_get_voice_assistant_returns_shared_instance(monkeypatch):
    module = importlib.import_module(VOICE_MODULE)
    monkeypatch.setattr(module, "_voice_assistant_instance", None)

    first = module.get_voice_assistant(cfg=DummyConfig())
    second = module.get_voice_assistant(cfg=DummyConfig(wake_word="另一个唤醒词"))

    assert first is second
    assert first is not None


def test_voice_assistant_rejects_missing_required_config():
    module = importlib.import_module(VOICE_MODULE)
    config = DummyConfig()
    del config.values["plugins.voice_assistant.languages.whisper"]

    try:
        module.VoiceAssistantPlugin(cfg=config)
    except ValueError as exc:
        assert "plugins.voice_assistant.languages.whisper" in str(exc)
    else:
        raise AssertionError("缺少必需配置时应明确失败")


@pytest.mark.parametrize(
    ("backend", "method_name", "language"),
    (("google", "recognize_google", "zh-CN"), ("sphinx", "recognize_sphinx", "en-US")),
)
def test_voice_assistant_dispatches_configured_method_backend(backend, method_name, language):
    module = importlib.import_module(VOICE_MODULE)
    assistant = module.VoiceAssistantPlugin(cfg=DummyConfig(asr_backend=backend))
    assistant._recognizer = MagicMock()
    getattr(assistant._recognizer, method_name).return_value = f"{backend}-result"

    assert assistant._recognize_audio("audio") == f"{backend}-result"
    getattr(assistant._recognizer, method_name).assert_called_once_with("audio", language=language)


def test_whisper_backend_caches_model_and_uses_backend_language(monkeypatch):
    from yolov8.plugins.voice_backends import WhisperASRBackend

    model = MagicMock()
    model.transcribe.return_value = {"text": " 小牛启动 "}
    load_model = MagicMock(return_value=model)
    monkeypatch.setitem(sys.modules, "whisper", SimpleNamespace(load_model=load_model))
    backend = WhisperASRBackend(model_name="base", language="chinese", device="auto")

    backend.prepare()
    backend.prepare()
    audio = MagicMock()
    audio.get_raw_data.return_value = np.array([0, 16384, -16384], dtype=np.int16).tobytes()

    assert backend.recognize(None, audio) == " 小牛启动 "
    load_model.assert_called_once_with("base")
    audio.get_raw_data.assert_called_once_with(convert_rate=16_000, convert_width=2)
    waveform = model.transcribe.call_args.args[0]
    assert waveform.tolist() == pytest.approx([0.0, 0.5, -0.5])
    assert model.transcribe.call_args.kwargs == {"language": "chinese"}

    backend.close()
    with pytest.raises(RuntimeError, match="尚未准备"):
        backend.recognize(None, audio)


@pytest.mark.parametrize(
    ("overrides", "message"),
    (
        ({"wake_word": ""}, "唤醒词不能为空"),
        ({"asr_backend": "unknown"}, "不支持的语音识别后端"),
        ({"listen_timeout": 0}, "listen_timeout"),
    ),
)
def test_voice_assistant_rejects_invalid_config(overrides, message):
    module = importlib.import_module(VOICE_MODULE)
    with pytest.raises(ValueError, match=message):
        module.VoiceAssistantPlugin(cfg=DummyConfig(**overrides))


def test_voice_assistant_start_reports_backend_dependency_before_thread(monkeypatch):
    module = importlib.import_module(VOICE_MODULE)
    assistant = module.VoiceAssistantPlugin(cfg=DummyConfig(enabled=True, asr_backend="whisper"))
    monkeypatch.setitem(sys.modules, "speech_recognition", MagicMock())
    monkeypatch.setattr(assistant, "_module_available", lambda module_name: module_name != "whisper")

    with pytest.raises(module.PluginNotAvailable, match="whisper"):
        assistant.start()

    assert assistant.is_running is False


def test_voice_assistant_uses_configured_microphone_device(monkeypatch):
    module = importlib.import_module(VOICE_MODULE)
    assistant = module.VoiceAssistantPlugin(
        cfg=DummyConfig(enabled=True, asr_backend="google", microphone_device_index=3)
    )
    wait_timeout_error = type("WaitTimeoutError", (Exception,), {})
    recognizer = MagicMock()

    def stop_listening(*_args, **_kwargs):
        assistant._stop_flag = True
        raise wait_timeout_error()

    recognizer.listen.side_effect = stop_listening
    microphone_context = MagicMock()
    microphone_factory = MagicMock(return_value=microphone_context)
    speech_module = SimpleNamespace(
        Recognizer=MagicMock(return_value=recognizer),
        Microphone=microphone_factory,
        WaitTimeoutError=wait_timeout_error,
        UnknownValueError=type("UnknownValueError", (Exception,), {}),
        RequestError=type("RequestError", (Exception,), {}),
    )
    backend = MagicMock()
    assistant._backend = backend
    monkeypatch.setitem(sys.modules, "speech_recognition", speech_module)

    assistant.run()

    microphone_factory.assert_called_once_with(device_index=3)
    backend.prepare.assert_called_once_with()
    backend.close.assert_called_once_with()


def test_plugins_defensive_cfg_loading():
    from yolov8.plugins.gesture_engine import GestureEngine, GesturePlugin
    from yolov8.plugins.tts import TTSPlugin
    from yolov8.plugins.voice_assistant import VoiceAssistantPlugin

    mock_cm = MagicMock()
    values = {
        "plugins.tts.enabled": False,
        "plugins.tts.engine": "pyttsx3",
        "plugins.tts.rate": 150,
        "plugins.tts.volume": 0.9,
        "plugins.voice_assistant.enabled": False,
        "plugins.voice_assistant.wake_word": "小牛",
        "plugins.voice_assistant.asr_backend": "whisper",
        "plugins.voice_assistant.listen_timeout": 2.0,
        "plugins.voice_assistant.phrase_time_limit": 5.0,
        "plugins.voice_assistant.languages.google": "zh-CN",
        "plugins.voice_assistant.languages.sphinx": "en-US",
        "plugins.voice_assistant.languages.whisper": "chinese",
        "plugins.voice_assistant.whisper_model": "base",
        "plugins.voice_assistant.whisper_device": "auto",
        "plugins.voice_assistant.ambient_noise_duration": 1.0,
        "plugins.voice_assistant.stop_timeout_ms": 3000,
            "plugins.gesture.enabled": False,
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
        "plugins.gesture.debounce_frames": 5,
        "plugins.gesture.thread_sleep_ms": 30,
        "plugins.gesture.gesture_map": {},
        "plugins.gesture.stop_timeout_ms": 3000,
    }
    mock_cm.get.side_effect = lambda key, default=None: values.get(key, default)

    with patch("yolov8.utils.common.env_config.get_config_manager", return_value=mock_cm):
        tts = TTSPlugin(cfg=None)
        assert tts is not None
        assert tts.is_running is False

        assistant = VoiceAssistantPlugin(cfg=None)
        assert assistant is not None
        assert assistant.is_running is False

        gesture = GestureEngine(cfg=None)
        assert gesture is not None
        assert gesture.is_running is False

        assert GesturePlugin is GestureEngine
