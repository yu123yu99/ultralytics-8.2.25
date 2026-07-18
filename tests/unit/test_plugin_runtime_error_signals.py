from yolov8.plugins.voice_assistant import VoiceAssistantPlugin


class _VoiceConfig:
    values = {
        "plugins.voice_assistant.enabled": True,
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
        "plugins.voice_assistant.stop_timeout_ms": 1000,
        "plugins.voice_assistant.microphone_device_index": None,
    }

    def get(self, key, default=None):
        return self.values.get(key, default)


def test_voice_assistant_emits_runtime_error_on_backend_failure():
    closed = []

    class _FailingBackend:
        required_modules = ()

        def prepare(self):
            raise RuntimeError("模型加载失败")

        def close(self):
            closed.append(True)

    assistant = VoiceAssistantPlugin(_VoiceConfig())
    assistant._backend = _FailingBackend()
    errors = []
    assistant.runtime_error.connect(errors.append)

    assistant.run()

    assert errors == ["语音助手线程异常: 模型加载失败"]
    assert closed == [True]
