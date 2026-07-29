#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
注意力配置历史记录管理

功能：
- 保存配置历史
- 加载历史配置
- 对比不同配置
"""

from __future__ import annotations

from typing import Optional, List, Dict, Any
import logging
import json
from pathlib import Path
from datetime import datetime


_DEFAULT_HISTORY_KEY = "paths.attention_history.file"
_DEFAULT_HISTORY_FILE = "config/attention_history.json"


def _ensure_logger(logger: Optional[logging.Logger] = None) -> logging.Logger:
    if logger is not None:
        return logger
    return logging.getLogger(__name__)


def _get_path_helper():
    from yolov8.utils.common.path import get_path_helper

    return get_path_helper()


def _resolve_default_history_file() -> Path:
    try:
        path_helper = _get_path_helper()
        return Path(
            path_helper.get_path(
                _DEFAULT_HISTORY_KEY, default=_DEFAULT_HISTORY_FILE, create=False
            )
        )
    except Exception as exc:
        logging.getLogger(__name__).debug("PathHelper could not resolve attention history path: %s", exc)

    try:
        from yolov8.utils.config import get_config

        cfg = get_config()
        if hasattr(cfg, "get"):
            return Path(cfg.get(_DEFAULT_HISTORY_KEY, default=_DEFAULT_HISTORY_FILE))
    except Exception as exc:
        logging.getLogger(__name__).debug("Config manager could not resolve attention history path: %s", exc)

    return Path(_DEFAULT_HISTORY_FILE)


class AttentionConfigHistory:
    """注意力配置历史管理器"""

    def __init__(
        self, history_file: Optional[str] = None, max_history: int = 50
    ) -> None:
        """
        Args:
            history_file: 历史文件路径，如果为None，使用默认路径
            max_history: 最大保存的历史记录数
        """
        if history_file is None:
            history_file = _resolve_default_history_file()

        self.history_file = Path(history_file)
        self.max_history = max(0, int(max_history))
        self.history: List[Dict[str, Any]] = []
        self._load_history()

    def _load_history(self) -> None:
        """加载历史记录"""
        try:
            if self.history_file.exists():
                with open(self.history_file, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                self.history = loaded if isinstance(loaded, list) else []
                self._trim_history()
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "Failed to load attention configuration history from %s: %s",
                self.history_file,
                exc,
            )
            self.history = []

    def _save_history(self) -> None:
        """保存历史记录"""
        try:
            self.history_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.history_file, "w", encoding="utf-8") as f:
                json.dump(self.history, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logging.warning(f"保存配置历史失败: {e}")

    def add_config(
        self, config: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        添加配置到历史

        Args:
            config: 注意力配置
            metadata: 元数据（如训练结果、性能指标等）

        Returns:
            配置ID
        """
        now = datetime.now()
        config_id = self._new_config_id(now)

        entry = {
            "id": config_id,
            "timestamp": now.isoformat(),
            "config": config,
            "metadata": metadata or {},
        }

        self.history.append(entry)

        self._trim_history()

        self._save_history()
        return config_id

    def get_history(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        获取历史记录

        Args:
            limit: 限制返回的记录数，如果为None，返回所有

        Returns:
            历史记录列表
        """
        if limit is None:
            return self.history.copy()
        if limit <= 0:
            return []
        return self.history[-limit:].copy()

    def get_config(self, config_id: str) -> Optional[Dict[str, Any]]:
        """
        根据ID获取配置

        Args:
            config_id: 配置ID

        Returns:
            配置字典，如果不存在返回None
        """
        for entry in self.history:
            if entry["id"] == config_id:
                return entry["config"]
        return None

    def compare_configs(
        self, config_id1: str, config_id2: str
    ) -> Optional[Dict[str, Any]]:
        """
        对比两个配置

        Args:
            config_id1: 第一个配置ID
            config_id2: 第二个配置ID

        Returns:
            对比结果字典
        """
        config1 = self.get_config(config_id1)
        config2 = self.get_config(config_id2)

        if config1 is None or config2 is None:
            return None

        # 获取元数据
        metadata1 = None
        metadata2 = None
        for entry in self.history:
            if entry["id"] == config_id1:
                metadata1 = entry.get("metadata", {})
            if entry["id"] == config_id2:
                metadata2 = entry.get("metadata", {})

        comparison = {
            "config1": {"id": config_id1, "config": config1, "metadata": metadata1},
            "config2": {"id": config_id2, "config": config2, "metadata": metadata2},
            "differences": self._find_differences(config1, config2),
        }

        return comparison

    def _find_differences(
        self, config1: Dict[str, Any], config2: Dict[str, Any]
    ) -> Dict[str, Any]:
        """找出两个配置的差异"""
        differences = {}

        # 比较组合类型
        if config1.get("combination_type") != config2.get("combination_type"):
            differences["combination_type"] = {
                "config1": config1.get("combination_type"),
                "config2": config2.get("combination_type"),
            }

        # 比较模块
        modules1 = set(config1.get("modules", []))
        modules2 = set(config2.get("modules", []))
        if modules1 != modules2:
            differences["modules"] = {
                "only_in_config1": list(modules1 - modules2),
                "only_in_config2": list(modules2 - modules1),
                "common": list(modules1 & modules2),
            }

        # 比较层位置
        layers1 = config1.get("layers")
        layers2 = config2.get("layers")
        if layers1 != layers2:
            differences["layers"] = {"config1": layers1, "config2": layers2}

        return differences

    def _new_config_id(self, now: datetime) -> str:
        base_id = now.strftime("%Y%m%d_%H%M%S_%f")
        existing_ids = {
            str(entry.get("id")) for entry in self.history if isinstance(entry, dict)
        }
        if base_id not in existing_ids:
            return base_id

        suffix = 1
        while f"{base_id}_{suffix}" in existing_ids:
            suffix += 1
        return f"{base_id}_{suffix}"

    def _trim_history(self) -> None:
        if self.max_history == 0:
            self.history = []
        elif len(self.history) > self.max_history:
            self.history = self.history[-self.max_history :]

    def clear_history(self) -> None:
        """清空历史记录"""
        self.history = []
        self._save_history()


def get_config_history(history_file: Optional[str] = None) -> AttentionConfigHistory:
    """获取配置历史管理器实例"""
    return AttentionConfigHistory(history_file)


__all__ = [
    "AttentionConfigHistory",
    "get_config_history",
]
