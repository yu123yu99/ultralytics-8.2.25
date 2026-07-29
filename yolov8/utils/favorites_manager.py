#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
收藏夹管理器
管理收藏的模型、数据集、实验等
"""

import json
import logging
from typing import Dict, List, Optional
from pathlib import Path
from datetime import datetime

try:
    from yolov8.utils.common_init import init_common_modules

    config, logger, path_helper = init_common_modules()
except Exception:
    logger = logging.getLogger(__name__)
    config = None


class FavoritesManager:
    """收藏夹管理器"""

    def __init__(self, storage_file: Optional[str] = None, logger: Optional[logging.Logger] = None):
        """
        初始化收藏夹管理器

        Args:
            storage_file: 存储文件路径
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)

        if storage_file is None:
            storage_file = "config/favorites.json"

        self.storage_file = Path(storage_file)
        self.storage_file.parent.mkdir(parents=True, exist_ok=True)

        # 分类收藏
        self.favorites: Dict[str, List[Dict]] = {"models": [], "datasets": [], "experiments": [], "files": []}

        self.load_favorites()

    def add_favorite(
        self,
        category: str,
        item_id: str,
        item_name: str,
        item_path: Optional[str] = None,
        metadata: Optional[Dict] = None,
    ):
        """
        添加收藏

        Args:
            category: 类别 ('models', 'datasets', 'experiments', 'files')
            item_id: 项目ID
            item_name: 项目名称
            item_path: 项目路径（可选）
            metadata: 元数据（可选）
        """
        if category not in self.favorites:
            self.logger.warning(f"未知类别: {category}")
            return

        # 检查是否已存在
        existing = [f for f in self.favorites[category] if f.get("id") == item_id]
        if existing:
            self.logger.info(f"项目已存在于收藏夹: {item_id}")
            return

        favorite = {
            "id": item_id,
            "name": item_name,
            "path": item_path,
            "added_at": datetime.now().isoformat(),
            "metadata": metadata or {},
        }

        self.favorites[category].append(favorite)
        self.save_favorites()
        self.logger.info(f"已添加到收藏夹: {item_name}")

    def remove_favorite(self, category: str, item_id: str):
        """移除收藏"""
        if category not in self.favorites:
            return False

        original_count = len(self.favorites[category])
        self.favorites[category] = [f for f in self.favorites[category] if f.get("id") != item_id]

        removed = len(self.favorites[category]) < original_count
        if removed:
            self.save_favorites()

        return removed

    def is_favorite(self, category: str, item_id: str) -> bool:
        """检查是否已收藏"""
        if category not in self.favorites:
            return False

        return any(f.get("id") == item_id for f in self.favorites[category])

    def get_favorites(self, category: str) -> List[Dict]:
        """获取收藏列表"""
        return self.favorites.get(category, [])

    def get_all_favorites(self) -> Dict[str, List[Dict]]:
        """获取所有收藏"""
        return self.favorites.copy()

    def load_favorites(self):
        """加载收藏"""
        if not self.storage_file.exists():
            return

        try:
            with open(self.storage_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            for category in self.favorites.keys():
                self.favorites[category] = data.get(category, [])
        except Exception as e:
            self.logger.warning(f"加载收藏失败: {e}")

    def save_favorites(self):
        """保存收藏"""
        try:
            data = {**self.favorites, "last_updated": datetime.now().isoformat()}

            with open(self.storage_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.logger.error(f"保存收藏失败: {e}")


def create_favorites_manager(
    storage_file: Optional[str] = None, logger: Optional[logging.Logger] = None
) -> FavoritesManager:
    """创建收藏夹管理器"""
    return FavoritesManager(storage_file, logger)
