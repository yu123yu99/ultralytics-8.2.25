"""语音助手 ASR 后端适配器。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

import numpy as np

SUPPORTED_ASR_BACKENDS = frozenset({"google", "sphinx", "whisper"})

_WHISPER_SAMPLE_RATE = 16_000
_PCM16_SAMPLE_WIDTH = 2
_PCM16_SCALE = 32_768.0


class ASRBackend(ABC):
    """语音识别后端统一接口。"""

    required_modules: tuple[str, ...] = ()

    def prepare(self) -> None:
        """在线程内准备重资源。"""
        return None

    @abstractmethod
    def recognize(self, recognizer, audio) -> str:
        """识别一段 SpeechRecognition AudioData。"""

    def close(self) -> None:
        """释放后端资源。"""
        return None


class MethodASRBackend(ASRBackend):
    """调用 SpeechRecognition 内建方法的轻量后端。"""

    def __init__(self, method_name: str, language: str, required_modules: tuple[str, ...] = ()) -> None:
        self.required_modules = required_modules
        self._method_name = method_name
        self._language = language

    def recognize(self, recognizer, audio) -> str:
        method = getattr(recognizer, self._method_name)
        return str(method(audio, language=self._language))


class WhisperASRBackend(ASRBackend):
    """缓存 OpenAI Whisper 模型的本地识别后端。"""

    required_modules = ("whisper",)

    def __init__(self, model_name: str, language: str, device: str) -> None:
        self._model_name = model_name
        self._language = language
        self._device = device
        self._model = None

    def prepare(self) -> None:
        if self._model is not None:
            return
        import whisper

        load_options = {} if self._device == "auto" else {"device": self._device}
        self._model = whisper.load_model(self._model_name, **load_options)

    def recognize(self, recognizer, audio) -> str:
        del recognizer
        if self._model is None:
            raise RuntimeError("Whisper 模型尚未准备")

        pcm_data = audio.get_raw_data(convert_rate=_WHISPER_SAMPLE_RATE, convert_width=_PCM16_SAMPLE_WIDTH)
        waveform = np.frombuffer(pcm_data, dtype=np.int16).astype(np.float32) / _PCM16_SCALE
        result: Any = self._model.transcribe(waveform, language=self._language)
        if isinstance(result, Mapping):
            return str(result.get("text", ""))
        return str(result)

    def close(self) -> None:
        self._model = None


def create_asr_backend(name: str, language: str, whisper_model: str, whisper_device: str) -> ASRBackend:
    """根据统一配置创建 ASR 后端。"""
    if name == "google":
        return MethodASRBackend("recognize_google", language)
    if name == "sphinx":
        return MethodASRBackend("recognize_sphinx", language, required_modules=("pocketsphinx",))
    if name == "whisper":
        return WhisperASRBackend(whisper_model, language, whisper_device)
    raise ValueError(f"不支持的语音识别后端: {name}")


__all__ = [
    "ASRBackend",
    "MethodASRBackend",
    "SUPPORTED_ASR_BACKENDS",
    "WhisperASRBackend",
    "create_asr_backend",
]
