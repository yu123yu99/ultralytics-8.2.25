#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型市场/模型库模块
支持模型分享、版本管理、性能对比
"""

import json
import logging
from typing import Dict, List, Optional, Any
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime

from yolov8.utils.common.hashing import hash_text


@dataclass
class ModelInfo:
    """模型信息"""

    model_id: str
    name: str
    version: str
    author: str
    description: str
    model_path: str
    performance_metrics: Dict[str, float] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    download_count: int = 0
    rating: float = 0.0


class ModelMarketplace:
    """
    模型市场管理器
    """

    def __init__(self, marketplace_dir: str = "model_marketplace", logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        self.marketplace_dir = Path(marketplace_dir)
        self.marketplace_dir.mkdir(parents=True, exist_ok=True)

        self.models: Dict[str, ModelInfo] = {}
        self.metadata_file = self.marketplace_dir / "models.json"
        self._load_metadata()

    def register_model(
        self,
        model_path: str,
        name: str,
        author: str,
        description: str = "",
        tags: Optional[List[str]] = None,
        performance_metrics: Optional[Dict[str, float]] = None,
    ) -> str:
        """注册模型"""
        model_id = self._generate_model_id(model_path)

        model_info = ModelInfo(
            model_id=model_id,
            name=name,
            version="1.0.0",
            author=author,
            description=description,
            model_path=model_path,
            tags=tags or [],
            performance_metrics=performance_metrics or {},
        )

        self.models[model_id] = model_info
        self._save_metadata()

        self.logger.info(f"模型已注册: {name} ({model_id})")
        return model_id

    def compare_models(self, model_ids: List[str]) -> Dict[str, Any]:
        """对比模型性能"""
        comparison = {}

        for model_id in model_ids:
            if model_id in self.models:
                comparison[model_id] = self.models[model_id].performance_metrics

        return comparison

    def delete_model(self, model_id: Optional[str] = None, model_name: Optional[str] = None) -> bool:
        """删除模型"""
        if model_id:
            if model_id in self.models:
                del self.models[model_id]
                self._save_metadata()
                self.logger.info(f"模型已删除: {model_id}")
                return True
        elif model_name:
            # 通过名称查找并删除
            model_to_delete = None
            for mid, model_info in self.models.items():
                if model_info.name == model_name:
                    model_to_delete = mid
                    break

            if model_to_delete:
                del self.models[model_to_delete]
                self._save_metadata()
                self.logger.info(f"模型已删除: {model_name} ({model_to_delete})")
                return True

        return False

    def get_model_by_name(self, model_name: str) -> Optional[ModelInfo]:
        """通过名称获取模型信息"""
        for model_info in self.models.values():
            if model_info.name == model_name:
                return model_info
        return None

    def _generate_model_id(self, model_path: str) -> str:
        """生成模型ID"""
        content = f"{model_path}_{datetime.now().isoformat()}"
        return hash_text(content)[:16]

    def _load_metadata(self):
        """加载元数据"""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for model_data in data.get("models", []):
                        model_info = ModelInfo(**model_data)
                        self.models[model_info.model_id] = model_info
            except Exception as e:
                self.logger.warning(f"加载模型市场元数据失败: {e}")

    def _save_metadata(self):
        """保存元数据"""
        try:
            data = {
                "models": [
                    {
                        "model_id": m.model_id,
                        "name": m.name,
                        "version": m.version,
                        "author": m.author,
                        "description": m.description,
                        "model_path": m.model_path,
                        "performance_metrics": m.performance_metrics,
                        "tags": m.tags,
                        "created_at": m.created_at.isoformat(),
                        "download_count": m.download_count,
                        "rating": m.rating,
                    }
                    for m in self.models.values()
                ]
            }
            with open(self.metadata_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.logger.error(f"保存模型市场元数据失败: {e}")


def create_model_marketplace(
    marketplace_dir: str = "model_marketplace", logger: Optional[logging.Logger] = None
) -> ModelMarketplace:
    """创建模型市场实例"""
    return ModelMarketplace(marketplace_dir=marketplace_dir, logger=logger)
