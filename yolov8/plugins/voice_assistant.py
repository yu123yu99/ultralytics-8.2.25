"""语音助手插件。"""

from __future__ import annotations

from abc import ABCMeta, abstractmethod
import importlib.util
import logging
import sys
import threading
from typing import Any, Callable

from yolov8.plugins import BasePlugin, PluginNotAvailable
from yolov8.plugins.voice_backends import SUPPORTED_ASR_BACKENDS, create_asr_backend
from yolov8.utils.common.env_config import ConfigManager

logger = logging.getLogger(__name__)

try:
    from PySide6.QtCore import QThread, Signal

    PYSIDE_AVAILABLE = True
except ImportError:
    PYSIDE_AVAILABLE = False

    class _FallbackBoundSignal:
        """无 Qt 环境下与实例绑定的最小信号实现。"""

        def __init__(self) -> None:
            self._callbacks: list[Callable[..., Any]] = []
            self._lock = threading.RLock()

        def connect(self, callback: Callable[..., Any], *_args, **_kwargs) -> None:
            with self._lock:
                if callback not in self._callbacks:
                    self._callbacks.append(callback)

        def disconnect(self, callback: Callable[..., Any] | None = None) -> None:
            with self._lock:
                if callback is None:
                    self._callbacks.clear()
                elif callback in self._callbacks:
                    self._callbacks.remove(callback)

        def emit(self, *args, **kwargs) -> None:
            with self._lock:
                callbacks = tuple(self._callbacks)
            for callback in callbacks:
                try:
                    callback(*args, **kwargs)
                except Exception:
                    logger.exception("语音助手降级信号回调执行失败")

    class Signal:
        """模拟 Qt Signal 描述符，确保回调不会跨实例泄漏。"""

        def __init__(self, *_types) -> None:
            self._storage_name = ""

        def __set_name__(self, _owner, name: str) -> None:
            self._storage_name = f"_fallback_signal_{name}"

        def __get__(self, instance, _owner=None):
            if instance is None:
                return self
            signal = instance.__dict__.get(self._storage_name)
            if signal is None:
                signal = _FallbackBoundSignal()
                instance.__dict__[self._storage_name] = signal
            return signal

    class QThread:
        """无 Qt 环境下可重复启动的 QThread 兼容层。"""

        def __init__(self, parent=None) -> None:
            del parent
            self._thread: threading.Thread | None = None

        def start(self) -> None:
            if self.isRunning():
                return
            self._thread = threading.Thread(target=self.run, daemon=True)
            self._thread.start()

        @abstractmethod
        def run(self) -> None:
            raise NotImplementedError

        def wait(self, timeout: int | None = None) -> bool:
            if self._thread is None:
                return True
            self._thread.join(timeout=None if timeout is None else timeout / 1000.0)
            return not self._thread.is_alive()

        def isRunning(self) -> bool:
            return self._thread is not None and self._thread.is_alive()


class VoiceAssistantMeta(ABCMeta, type(QThread)):
    """合并 BasePlugin 与 QThread 所需的元类。"""


class VoiceAssistantPlugin(BasePlugin, QThread, metaclass=VoiceAssistantMeta):
    """在独立线程监听唤醒词，并将识别出的命令通过信号发送给上层。"""

    assistant_woken = Signal()
    command_recognized = Signal(str)
    runtime_error = Signal(str)

    def __init__(self, cfg: ConfigManager | None = None) -> None:
        if cfg is None:
            from yolov8.utils.common.env_config import get_config_manager

            cfg = get_config_manager()

        BasePlugin.__init__(self, cfg)
        QThread.__init__(self)

        self._is_enabled = bool(self._require_config("plugins.voice_assistant.enabled"))
        self._wake_word = str(self._require_config("plugins.voice_assistant.wake_word"))
        self._asr_backend = str(self._require_config("plugins.voice_assistant.asr_backend")).strip().lower()
        self._listen_timeout = float(self._require_config("plugins.voice_assistant.listen_timeout"))
        self._phrase_time_limit = float(self._require_config("plugins.voice_assistant.phrase_time_limit"))
        self._languages = {
            backend: str(self._require_config(f"plugins.voice_assistant.languages.{backend}"))
            for backend in SUPPORTED_ASR_BACKENDS
        }
        self._whisper_model = str(self._require_config("plugins.voice_assistant.whisper_model"))
        self._whisper_device = str(self._require_config("plugins.voice_assistant.whisper_device")).strip().lower()
        self._ambient_noise_duration = float(self._require_config("plugins.voice_assistant.ambient_noise_duration"))
        self._stop_timeout_ms = int(self._require_config("plugins.voice_assistant.stop_timeout_ms"))
        microphone_device_index = self.cfg.get("plugins.voice_assistant.microphone_device_index", None)
        self._microphone_device_index = (
            None if microphone_device_index is None else int(microphone_device_index)
        )
        self._validate_config()
        self._backend = create_asr_backend(
            self._asr_backend,
            self._languages[self._asr_backend],
            self._whisper_model,
            self._whisper_device,
        )
        self._stop_flag = False
        self._recognizer = None
        self._mic = None

    @property
    def intent_signal(self):
        """供工业指令路由器使用的兼容信号名称。"""
        return self.command_recognized

    def _require_config(self, key: str) -> Any:
        value = self.cfg.get(key, None)
        if value is None:
            raise ValueError(f"缺少语音助手配置项: {key}")
        return value

    def _validate_config(self) -> None:
        if not self._wake_word.strip():
            raise ValueError("语音助手唤醒词不能为空")
        if self._asr_backend not in SUPPORTED_ASR_BACKENDS:
            raise ValueError(f"不支持的语音识别后端: {self._asr_backend}")
        empty_languages = [backend for backend, language in self._languages.items() if not language.strip()]
        if empty_languages:
            raise ValueError(f"语音助手后端语言不能为空: {', '.join(sorted(empty_languages))}")
        if not self._whisper_model.strip():
            raise ValueError("Whisper 模型名称不能为空")
        if not self._whisper_device:
            raise ValueError("Whisper 设备配置不能为空")
        if self._microphone_device_index is not None and self._microphone_device_index < 0:
            raise ValueError("麦克风设备索引不能小于 0")
        positive_values = {
            "plugins.voice_assistant.listen_timeout": self._listen_timeout,
            "plugins.voice_assistant.phrase_time_limit": self._phrase_time_limit,
            "plugins.voice_assistant.ambient_noise_duration": self._ambient_noise_duration,
            "plugins.voice_assistant.stop_timeout_ms": self._stop_timeout_ms,
        }
        invalid_keys = [key for key, value in positive_values.items() if value <= 0]
        if invalid_keys:
            raise ValueError(f"语音助手配置必须大于 0: {', '.join(invalid_keys)}")

    @staticmethod
    def _module_available(module_name: str) -> bool:
        if module_name in sys.modules:
            return True
        try:
            return importlib.util.find_spec(module_name) is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            return False

    def start(self) -> None:
        if not self._is_enabled:
            logger.info("语音助手未启用，跳过监听线程启动")
            return
        if self.isRunning():
            logger.debug("语音助手监听线程已在运行")
            return
        try:
            import speech_recognition as sr  # noqa: F401
        except ImportError as exc:
            raise PluginNotAvailable(f"语音助手缺少录音依赖: {exc}。请安装 SpeechRecognition 和 PyAudio") from exc

        required_modules = ("pyaudio", *self._backend.required_modules)
        missing_modules = [module for module in required_modules if not self._module_available(module)]
        if missing_modules:
            raise PluginNotAvailable(f"语音助手缺少当前后端依赖: {', '.join(missing_modules)}")

        self._enabled = True
        self._stop_flag = False
        logger.info("语音助手已启动，等待唤醒词: %s", self._wake_word)
        QThread.start(self)

    def stop(self) -> None:
        self._stop_flag = True
        if self.wait(self._stop_timeout_ms):
            self._enabled = False
        else:
            logger.warning("语音助手未能在 %d ms 内停止", self._stop_timeout_ms)

    def run(self) -> None:
        """执行录音与语音识别循环。"""
        try:
            import speech_recognition as sr

            self._backend.prepare()
            if self._stop_flag:
                return
            self._recognizer = sr.Recognizer()
            self._mic = sr.Microphone(device_index=self._microphone_device_index)
            with self._mic as source:
                self._recognizer.adjust_for_ambient_noise(source, duration=self._ambient_noise_duration)
            if self._stop_flag:
                return

            while not self._stop_flag:
                with self._mic as source:
                    try:
                        audio = self._recognizer.listen(
                            source,
                            timeout=self._listen_timeout,
                            phrase_time_limit=self._phrase_time_limit,
                        )
                    except sr.WaitTimeoutError:
                        continue

                try:
                    text = self._recognize_audio(audio).strip()
                    if not text or self._wake_word not in text:
                        continue

                    logger.info("检测到语音助手唤醒词: %s", self._wake_word)
                    self.assistant_woken.emit()
                    clean_command = text.replace(self._wake_word, "").strip()
                    if clean_command:
                        logger.debug("识别到语音指令: %s", clean_command)
                        self.command_recognized.emit(clean_command)
                except sr.UnknownValueError:
                    logger.debug("未能从当前音频中识别出有效文本")
                except sr.RequestError as exc:
                    logger.error("语音识别后端请求失败: %s", exc)
        except Exception as exc:
            message = f"语音助手线程异常: {exc}"
            logger.exception(message)
            self.runtime_error.emit(message)
        finally:
            self._backend.close()
            self._recognizer = None
            self._mic = None
            self._enabled = False

    def _recognize_audio(self, audio) -> str:
        return self._backend.recognize(self._recognizer, audio)


_voice_assistant_instance: VoiceAssistantPlugin | None = None
_voice_assistant_lock = threading.Lock()


def get_voice_assistant(cfg: ConfigManager | None = None) -> VoiceAssistantPlugin:
    """返回进程内共享的语音助手实例。"""
    global _voice_assistant_instance
    with _voice_assistant_lock:
        if _voice_assistant_instance is None:
            _voice_assistant_instance = VoiceAssistantPlugin(cfg=cfg)
        return _voice_assistant_instance


__all__ = [
    "PYSIDE_AVAILABLE",
    "QThread",
    "Signal",
    "VoiceAssistantPlugin",
    "get_voice_assistant",
]
