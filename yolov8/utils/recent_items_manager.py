#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最近使用记录管理器
记录最近使用的模型、数据集、文件等
"""

import json
import logging
from typing import Dict, List, Optional
from pathlib import Path
from datetime import datetime
from collections import deque

try:
    from yolov8.utils.common_init import init_common_modules

    config, logger, path_helper = init_common_modules()
except Exception:
    logger = logging.getLogger(__name__)
    config = None
    path_helper = None


_DEFAULT_STORAGE_KEY = "paths.recent_items.file"
_DEFAULT_STORAGE_FILE = "config/recent_items.json"


def _resolve_default_storage_file() -> Path:
    helper = globals().get("path_helper")
    if helper is not None and hasattr(helper, "get_path"):
        try:
            return Path(helper.get_path(_DEFAULT_STORAGE_KEY, default=_DEFAULT_STORAGE_FILE, create=False))
        except Exception:
            logger.debug("Failed to resolve recent items path from path helper", exc_info=True)

    cfg = globals().get("config")
    if cfg is not None and hasattr(cfg, "get"):
        try:
            return Path(cfg.get(_DEFAULT_STORAGE_KEY, default=_DEFAULT_STORAGE_FILE))
        except Exception:
            logger.debug("Failed to resolve recent items path from config", exc_info=True)

    return Path(_DEFAULT_STORAGE_FILE)


class RecentItemsManager:
    """最近使用记录管理器"""

    def __init__(
        self, max_items: int = 20, storage_file: Optional[str] = None, logger: Optional[logging.Logger] = None
    ):
        """
        初始化最近使用记录管理器

        Args:
            max_items: 最大记录数
            storage_file: 存储文件路径
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        self.max_items = max_items

        if storage_file is None:
            storage_file = _resolve_default_storage_file()

        self.storage_file = Path(storage_file)
        self.storage_file.parent.mkdir(parents=True, exist_ok=True)

        # 分类记录
        self.recent_models: deque = deque(maxlen=max_items)
        self.recent_datasets: deque = deque(maxlen=max_items)
        self.recent_files: deque = deque(maxlen=max_items)
        self.recent_experiments: deque = deque(maxlen=max_items)

        self.load_recent_items()

    def add_model(self, model_path: str, model_name: Optional[str] = None):
        """添加最近使用的模型"""
        item = {
            "path": model_path,
            "name": model_name or Path(model_path).name,
            "timestamp": datetime.now().isoformat(),
        }

        # 移除重复项
        self.recent_models = deque([m for m in self.recent_models if m["path"] != model_path], maxlen=self.max_items)
        self.recent_models.appendleft(item)

        self.save_recent_items()

    def add_dataset(self, dataset_path: str, dataset_name: Optional[str] = None):
        """添加最近使用的数据集"""
        item = {
            "path": dataset_path,
            "name": dataset_name or Path(dataset_path).name,
            "timestamp": datetime.now().isoformat(),
        }

        self.recent_datasets = deque(
            [d for d in self.recent_datasets if d["path"] != dataset_path], maxlen=self.max_items
        )
        self.recent_datasets.appendleft(item)

        self.save_recent_items()

    def add_file(self, file_path: str, file_name: Optional[str] = None):
        """添加最近使用的文件"""
        item = {"path": file_path, "name": file_name or Path(file_path).name, "timestamp": datetime.now().isoformat()}

        self.recent_files = deque([f for f in self.recent_files if f["path"] != file_path], maxlen=self.max_items)
        self.recent_files.appendleft(item)

        self.save_recent_items()

    def add_experiment(self, experiment_id: str, experiment_name: Optional[str] = None):
        """添加最近使用的实验"""
        item = {"id": experiment_id, "name": experiment_name or experiment_id, "timestamp": datetime.now().isoformat()}

        self.recent_experiments = deque(
            [e for e in self.recent_experiments if e["id"] != experiment_id], maxlen=self.max_items
        )
        self.recent_experiments.appendleft(item)

        self.save_recent_items()

    def get_recent_models(self, limit: Optional[int] = None) -> List[Dict]:
        """获取最近使用的模型"""
        items = list(self.recent_models)
        return items[:limit] if limit else items

    def get_recent_datasets(self, limit: Optional[int] = None) -> List[Dict]:
        """获取最近使用的数据集"""
        items = list(self.recent_datasets)
        return items[:limit] if limit else items

    def get_recent_files(self, limit: Optional[int] = None) -> List[Dict]:
        """获取最近使用的文件"""
        items = list(self.recent_files)
        return items[:limit] if limit else items

    def get_recent_experiments(self, limit: Optional[int] = None) -> List[Dict]:
        """获取最近使用的实验"""
        items = list(self.recent_experiments)
        return items[:limit] if limit else items

    def clear_recent_items(self, category: Optional[str] = None):
        """清空最近使用记录"""
        if category == "models" or category is None:
            self.recent_models.clear()
        if category == "datasets" or category is None:
            self.recent_datasets.clear()
        if category == "files" or category is None:
            self.recent_files.clear()
        if category == "experiments" or category is None:
            self.recent_experiments.clear()

        self.save_recent_items()

    def load_recent_items(self):
        """加载最近使用记录"""
        if not self.storage_file.exists():
            return

        try:
            with open(self.storage_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            self.recent_models = deque(data.get("models", []), maxlen=self.max_items)
            self.recent_datasets = deque(data.get("datasets", []), maxlen=self.max_items)
            self.recent_files = deque(data.get("files", []), maxlen=self.max_items)
            self.recent_experiments = deque(data.get("experiments", []), maxlen=self.max_items)
        except Exception as e:
            self.logger.warning(f"加载最近使用记录失败: {e}")

    def save_recent_items(self):
        """保存最近使用记录"""
        try:
            data = {
                "models": list(self.recent_models),
                "datasets": list(self.recent_datasets),
                "files": list(self.recent_files),
                "experiments": list(self.recent_experiments),
                "last_updated": datetime.now().isoformat(),
            }

            with open(self.storage_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.logger.error(f"保存最近使用记录失败: {e}")


def create_recent_items_manager(
    max_items: int = 20, storage_file: Optional[str] = None, logger: Optional[logging.Logger] = None
) -> RecentItemsManager:
    """创建最近使用记录管理器"""
    return RecentItemsManager(max_items, storage_file, logger)
