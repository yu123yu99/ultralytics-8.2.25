#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GUI 配置管理器
职责：作为 GUI 层访问配置的统一入口，内部代理到 ConfigManager 单例。

架构约定（2026-02-20）：
  - 禁止直接读写 config.yaml 文件，必须通过此类或 get_config_manager() 进行。
  - GUIConfigManager 不持有独立配置数据，所有读写均委托给 ConfigManager。
  - GUI 专属的便捷方法（get_attention/set_attention 等）在此层封装。
"""

from typing import Any, Dict, Optional

from yolov8.utils.config import get_config_manager
from yolov8.utils.inference_config import (
    DEFAULT_MODEL_PATH,
    build_inference_params,
    get_inference_model_path,
)


class GUIConfigManager:
    """
    GUI 层配置代理。

    内部将所有读写操作委托给 ConfigManager 单例，
    确保 GUI 层与训练/推理层读取同一份配置数据。
    """

    def __init__(self, config_path: Optional[str] = None):
        """
        初始化代理。

        Args:
            config_path: 保留参数以兼容旧调用方式，当前实现中忽略此参数，
                         统一由 ConfigManager._find_config() 自动定位配置文件。
        """
        self._manager = get_config_manager()

    # ------------------------------------------------------------------
    # 通用读写接口（透传给 ConfigManager）
    # ------------------------------------------------------------------

    def get(self, key: str, default=None):
        """用点号分隔的路径读取配置值，例如 get('training.epochs')。"""
        return self._manager.get(key, default)

    def set(self, key: str, value):
        """用点号分隔的路径写入配置值，例如 set('training.epochs', 100)。"""
        self._manager.set(key, value)

    def load(self) -> dict:
        """返回完整的配置字典（与 ConfigManager.data 同源）。"""
        return self._manager.data

    def save(self):
        """持久化保存当前配置到磁盘（委托给 ConfigManager）。"""
        return self._manager.save()

    def get_model_path(self, default: str = DEFAULT_MODEL_PATH) -> str:
        """Return the preferred inference model path with legacy fallbacks."""
        return get_inference_model_path(self._manager, default=default)

    def set_model_path(self, model_path: str):
        """Persist the preferred inference model path using the canonical key."""
        self._manager.set("prediction.model_path", model_path)

    def get_training_model_path(self, default: str = DEFAULT_MODEL_PATH) -> str:
        """Return the preferred training model path with a safe fallback to inference defaults."""
        value = self._manager.get("training.model_path", None)
        if value not in (None, ""):
            return value
        return self.get_model_path(default)

    def get_prediction_params(self, **overrides: Any) -> Dict[str, Any]:
        """Return canonical inference parameters for GUI consumers."""
        return build_inference_params(self._manager, **overrides)

    def get_prediction_max_det(self, default: int = 1000) -> int:
        """Return the preferred max detection count with backward compatibility."""
        value = self._manager.get("prediction.max_det", None)
        if value in (None, ""):
            value = self._manager.get("detection.max_detections", default)
        if value in (None, ""):
            value = default
        return int(value)

    # ------------------------------------------------------------------
    # GUI 专属便捷方法
    # ------------------------------------------------------------------

    def get_attention(self) -> list:
        """获取当前启用的注意力机制列表。"""
        return self._manager.get("model.attention.enabled", [])

    def set_attention(self, attention_list: list):
        """设置启用的注意力机制并持久化。"""
        self._manager.set("model.attention.enabled", attention_list)
        self._manager.save()

    def get_vlm_prompt(self) -> str:
        """获取 VLM 提示词。"""
        return self._manager.get("vlm.prompt", "")

    def set_vlm_prompt(self, prompt: str):
        """设置 VLM 提示词并持久化。"""
        self._manager.set("vlm.prompt", prompt)
        self._manager.save()

    def get_theme(self) -> str:
        """获取 GUI 主题。"""
        return self._manager.get("gui.theme", "dark")

    def set_theme(self, theme: str):
        """设置 GUI 主题并持久化。"""
        self._manager.set("gui.theme", theme)
        self._manager.save()

    def get_language(self) -> str:
        """获取 GUI 语言。"""
        return self._manager.get("gui.language", "zh_CN")

    def set_language(self, lang: str):
        """设置 GUI 语言并持久化。"""
        self._manager.set("gui.language", lang)
        self._manager.save()

    # ------------------------------------------------------------------
    # 向后兼容属性（原 GUIConfigManager 的 config_data 属性）
    # ------------------------------------------------------------------

    @property
    def config_data(self) -> dict:
        """向后兼容属性，等价于 load()。"""
        return self._manager.data

    @property
    def config_path(self):
        """返回实际配置文件路径。"""
        return self._manager._config_file
