#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
命令历史记录系统
记录用户的操作历史，支持搜索和回放
"""

import json
import logging
from typing import Dict, Optional, Any, List
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict
from collections import deque

try:
    from yolov8.utils.common_init import init_common_modules

    config, logger, path_helper = init_common_modules()
except Exception:
    logger = logging.getLogger(__name__)
    config = None


@dataclass
class CommandEntry:
    """命令条目"""

    command_id: str
    command_type: str  # train, predict, evaluate等
    command_args: Dict[str, Any]
    timestamp: str
    success: bool
    duration: Optional[float] = None
    result: Optional[Dict] = None
    favorite: bool = False  # 是否收藏


class CommandHistory:
    """命令历史记录"""

    def __init__(
        self, history_file: Optional[str] = None, max_history: int = 1000, logger: Optional[logging.Logger] = None
    ):
        """
        初始化命令历史记录

        Args:
            history_file: 历史文件路径
            max_history: 最大历史记录数
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        self.max_history = max_history

        if history_file is None:
            history_file = "config/command_history.json"

        self.history_file = Path(history_file)
        self.history_file.parent.mkdir(parents=True, exist_ok=True)

        self.history: deque = deque(maxlen=max_history)
        self.load_history()

    def add_command(
        self,
        command_type: str,
        command_args: Dict[str, Any],
        success: bool = True,
        duration: Optional[float] = None,
        result: Optional[Dict] = None,
        favorite: bool = False,
    ) -> str:
        """
        添加命令记录

        Args:
            command_type: 命令类型
            command_args: 命令参数
            success: 是否成功
            duration: 执行时长（秒）
            result: 执行结果

        Returns:
            命令ID
        """
        command_id = f"{command_type}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"

        entry = CommandEntry(
            command_id=command_id,
            command_type=command_type,
            command_args=command_args,
            timestamp=datetime.now().isoformat(),
            success=success,
            duration=duration,
            result=result,
            favorite=favorite,
        )

        self.history.append(entry)
        self.save_history()

        return command_id

    def get_history(self, command_type: Optional[str] = None, limit: Optional[int] = None) -> List[CommandEntry]:
        """
        获取历史记录

        Args:
            command_type: 命令类型过滤
            limit: 限制数量

        Returns:
            历史记录列表
        """
        history_list = list(self.history)

        if command_type:
            history_list = [h for h in history_list if h.command_type == command_type]

        if limit:
            history_list = history_list[-limit:]

        return history_list

    def search_history(self, query: str, command_type: Optional[str] = None) -> List[CommandEntry]:
        """
        搜索历史记录

        Args:
            query: 搜索关键词
            command_type: 命令类型过滤

        Returns:
            匹配的历史记录
        """
        results = []
        query_lower = query.lower()

        for entry in self.history:
            if command_type and entry.command_type != command_type:
                continue

            # 搜索命令类型
            if query_lower in entry.command_type.lower():
                results.append(entry)
                continue

            # 搜索参数
            args_str = json.dumps(entry.command_args, ensure_ascii=False).lower()
            if query_lower in args_str:
                results.append(entry)

        return results

    def toggle_favorite(self, command_id: str, favorite: bool = True) -> bool:
        """设置/取消收藏"""
        updated = False
        for entry in self.history:
            if entry.command_id == command_id:
                entry.favorite = favorite
                updated = True
                break
        if updated:
            self.save_history()
        return updated

    def get_favorites(self, limit: Optional[int] = None) -> List[CommandEntry]:
        """获取收藏的命令"""
        favorites = [e for e in self.history if e.favorite]
        if limit:
            favorites = favorites[-limit:]
        return favorites

    def replay_command(self, command_id: str) -> Optional[Dict]:
        """
        回放命令

        Args:
            command_id: 命令ID

        Returns:
            命令参数
        """
        for entry in self.history:
            if entry.command_id == command_id:
                return entry.command_args
        return None

    def clear_history(self, command_type: Optional[str] = None):
        """清空历史记录"""
        if command_type:
            self.history = deque([h for h in self.history if h.command_type != command_type], maxlen=self.max_history)
        else:
            self.history.clear()

        self.save_history()

    def load_history(self):
        """加载历史记录"""
        if not self.history_file.exists():
            return

        try:
            with open(self.history_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            for entry_data in data.get("history", []):
                entry = CommandEntry(**entry_data)
                self.history.append(entry)
        except Exception as e:
            self.logger.warning(f"加载命令历史失败: {e}")

    def save_history(self):
        """保存历史记录"""
        try:
            data = {"history": [asdict(entry) for entry in self.history], "last_updated": datetime.now().isoformat()}

            with open(self.history_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.logger.error(f"保存命令历史失败: {e}")


def create_command_history(
    history_file: Optional[str] = None, max_history: int = 1000, logger: Optional[logging.Logger] = None
) -> CommandHistory:
    """创建命令历史记录"""
    return CommandHistory(history_file, max_history, logger)
