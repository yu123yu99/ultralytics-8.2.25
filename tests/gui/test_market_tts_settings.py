import time

from yolov8.gui.widgets import market_tts_settings as settings_module


class _Config:
    def __init__(self):
        self.values = {
            "plugins.tts.enabled": False,
            "plugins.tts.engine": "pyttsx3",
            "plugins.tts.available_engines": ["pyttsx3"],
            "plugins.tts.rate": 150,
            "plugins.tts.rate_min": 80,
            "plugins.tts.rate_max": 300,
            "plugins.tts.rate_step": 10,
            "plugins.tts.volume": 0.9,
            "plugins.tts.volume_min": 0.0,
            "plugins.tts.volume_max": 1.0,
            "plugins.tts.volume_step": 0.1,
            "plugins.tts.volume_decimals": 1,
            "plugins.tts.preview_text": "试听文本",
            "plugins.tts.test_stop_timeout_ms": 1000,
        }
        self.saved = False

    def get(self, key, default=None):
        return self.values.get(key, default)

    def set(self, key, value):
        self.values[key] = value

    def save(self):
        self.saved = True
        return True


def test_tts_settings_persist_engine_rate_volume_and_preview(qtbot):
    config = _Config()
    widget = settings_module.TTSSettingsWidget(config)
    qtbot.addWidget(widget)
    widget.load()

    widget._enabled.setChecked(True)
    widget._rate.setValue(180)
    widget._volume.setValue(0.7)
    widget._preview_text.setText("新试听内容")
    widget.save()

    assert config.saved is True
    assert config.values["plugins.tts.enabled"] is True
    assert config.values["plugins.tts.engine"] == "pyttsx3"
    assert config.values["plugins.tts.rate"] == 180
    assert config.values["plugins.tts.volume"] == 0.7
    assert config.values["plugins.tts.preview_text"] == "新试听内容"


def test_tts_preview_runs_off_the_ui_thread_and_reports_success(qtbot, monkeypatch):
    events = []

    class _FakeTTSPlugin:
        def __init__(self, cfg=None):
            self.cfg = cfg
            self.is_running = False

        def start(self):
            self.is_running = self.cfg.get("plugins.tts.enabled", False)

        def speak(self, text):
            time.sleep(0.05)
            events.append(text)
            return True

        def stop(self):
            self.is_running = False

    from yolov8.plugins import tts as tts_module

    monkeypatch.setattr(tts_module, "TTSPlugin", _FakeTTSPlugin)
    widget = settings_module.TTSSettingsWidget(_Config())
    qtbot.addWidget(widget)
    widget.load()

    widget._start_test()

    assert widget._test_btn.isEnabled() is False
    qtbot.waitUntil(lambda: widget._test_worker is None, timeout=2000)
    assert events == ["试听文本"]
    assert widget._feedback.text() == "试听完成"
    assert widget._test_btn.isEnabled() is True


def test_tts_preview_reports_false_engine_result_as_failure(monkeypatch):
    class _FakeTTSPlugin:
        def __init__(self, cfg=None):
            self.is_running = False

        def start(self):
            self.is_running = True

        def speak(self, _text):
            return False

        def stop(self):
            self.is_running = False

    from yolov8.plugins import tts as tts_module

    monkeypatch.setattr(tts_module, "TTSPlugin", _FakeTTSPlugin)
    failures = []
    worker = settings_module._TTSTestWorker(_Config(), "试听文本")
    worker.failed.connect(failures.append)

    worker.run()

    assert failures == ["TTS 引擎未能完成试听"]
