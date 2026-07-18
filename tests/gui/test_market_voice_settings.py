from yolov8.gui.widgets.market_voice_settings import VoiceAssistantSettingsWidget


class _Config:
    def __init__(self):
        self.values = {
            "plugins.voice_assistant.enabled": False,
            "plugins.voice_assistant.microphone_device_index": None,
            "plugins.voice_assistant.wake_word": "小牛",
            "plugins.voice_assistant.asr_backend": "whisper",
            "plugins.voice_assistant.available_backends": ["whisper", "google", "sphinx"],
            "plugins.voice_assistant.whisper_model": "base",
            "plugins.voice_assistant.available_whisper_models": ["tiny", "base", "small"],
        }
        self.saved = False

    def get(self, key, default=None):
        return self.values.get(key, default)

    def set(self, key, value):
        self.values[key] = value

    def save(self):
        self.saved = True
        return True


def test_voice_settings_enumerates_and_persists_selected_device(qtbot, monkeypatch):
    import speech_recognition as sr

    monkeypatch.setattr(
        sr.Microphone,
        "list_microphone_names",
        staticmethod(lambda: ["USB Microphone", "Webcam Microphone"]),
    )
    config = _Config()
    widget = VoiceAssistantSettingsWidget(config)
    qtbot.addWidget(widget)
    widget.load()

    widget._microphone.setCurrentIndex(2)
    widget._backend.setCurrentText("google")
    widget._wake_word.setText("小牛助手")
    widget.save()

    assert config.saved is True
    assert config.values["plugins.voice_assistant.microphone_device_index"] == 1
    assert config.values["plugins.voice_assistant.asr_backend"] == "google"
    assert config.values["plugins.voice_assistant.wake_word"] == "小牛助手"
    assert widget._whisper_model.isEnabled() is False
