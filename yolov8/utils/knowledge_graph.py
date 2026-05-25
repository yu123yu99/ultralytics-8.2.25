#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
知识图谱模块兼容层
将 ai.knowledge_graph 中的类重新导出，以支持旧的导入路径
"""

from yolov8.utils.ai.knowledge_graph import (
    KnowledgeGraph,
    knowledge_graph,
)

__all__ = [
    "KnowledgeGraph",
    "knowledge_graph",
]
