#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工作流模板模块
提供工作流模板管理和生成功能
"""

import logging
from typing import Dict, List, Optional, Any
from pathlib import Path
import json
from dataclasses import dataclass, asdict


@dataclass
class WorkflowStep:
    """工作流步骤"""

    name: str
    type: str  # 'command', 'script', 'function'
    config: Dict[str, Any]
    enabled: bool = True
    depends_on: List[str] = None


@dataclass
class WorkflowTemplate:
    """工作流模板"""

    name: str
    description: str
    steps: List[WorkflowStep]
    version: str = "1.0"


class WorkflowTemplateManager:
    """
    工作流模板管理器
    管理和管理工作流模板
    """

    def __init__(self, templates_dir: str = "workflow_templates", logger: Optional[logging.Logger] = None):
        """
        初始化工作流模板管理器

        Args:
            templates_dir: 模板目录
            logger: 日志记录器
        """
        self.templates_dir = Path(templates_dir)
        self.templates_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger or logging.getLogger(__name__)

        self.templates: Dict[str, WorkflowTemplate] = {}

        # ✅ 新增：模板统计
        self._total_templates_created = 0
        self._total_templates_loaded = 0
        self._total_templates_saved = 0

    def create_template(
        self, name: str, description: str, steps: List[Dict[str, Any]], version: str = "1.0"
    ) -> WorkflowTemplate:
        """
        创建工作流模板

        Args:
            name: 模板名称
            description: 模板描述
            steps: 步骤列表
            version: 版本号

        Returns:
            工作流模板
        """
        workflow_steps = [
            WorkflowStep(
                name=step["name"],
                type=step.get("type", "command"),
                config=step.get("config", {}),
                enabled=step.get("enabled", True),
                depends_on=step.get("depends_on", []),
            )
            for step in steps
        ]

        template = WorkflowTemplate(name=name, description=description, steps=workflow_steps, version=version)

        self.templates[name] = template
        self._total_templates_created += 1
        self.logger.info(f"创建工作流模板: {name}")

        return template

    def save_template(self, template: WorkflowTemplate, filename: Optional[str] = None) -> bool:
        """
        保存模板到文件

        Args:
            template: 工作流模板
            filename: 文件名（None则使用模板名称）

        Returns:
            是否成功
        """
        try:
            if filename is None:
                filename = f"{template.name}.json"

            file_path = self.templates_dir / filename

            template_dict = {
                "name": template.name,
                "description": template.description,
                "version": template.version,
                "steps": [
                    {
                        "name": step.name,
                        "type": step.type,
                        "config": step.config,
                        "enabled": step.enabled,
                        "depends_on": step.depends_on or [],
                    }
                    for step in template.steps
                ],
            }

            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(template_dict, f, indent=2, ensure_ascii=False)

            self._total_templates_saved += 1
            self.logger.info(f"模板已保存: {file_path}")
            return True

        except Exception as e:
            self.logger.error(f"保存模板失败: {e}")
            return False

    def load_template(self, filename: str) -> Optional[WorkflowTemplate]:
        """
        从文件加载模板

        Args:
            filename: 文件名

        Returns:
            工作流模板（失败则返回None）
        """
        try:
            file_path = self.templates_dir / filename

            if not file_path.exists():
                self.logger.error(f"模板文件不存在: {file_path}")
                return None

            with open(file_path, "r", encoding="utf-8") as f:
                template_dict = json.load(f)

            steps = [
                WorkflowStep(
                    name=step["name"],
                    type=step.get("type", "command"),
                    config=step.get("config", {}),
                    enabled=step.get("enabled", True),
                    depends_on=step.get("depends_on", []),
                )
                for step in template_dict.get("steps", [])
            ]

            template = WorkflowTemplate(
                name=template_dict["name"],
                description=template_dict.get("description", ""),
                steps=steps,
                version=template_dict.get("version", "1.0"),
            )

            self.templates[template.name] = template
            self._total_templates_loaded += 1
            self.logger.info(f"模板已加载: {filename}")

            return template

        except Exception as e:
            self.logger.error(f"加载模板失败: {e}")
            return None

    def list_templates(self) -> List[str]:
        """
        列出所有模板

        Returns:
            模板名称列表
        """
        return list(self.templates.keys())

    def get_template(self, name: str) -> Optional[WorkflowTemplate]:
        """
        获取模板

        Args:
            name: 模板名称

        Returns:
            工作流模板（不存在则返回None）
        """
        return self.templates.get(name)

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取模板统计信息

        Returns:
            统计字典
        """
        return {
            "total_templates_created": self._total_templates_created,
            "total_templates_loaded": self._total_templates_loaded,
            "total_templates_saved": self._total_templates_saved,
            "total_templates": len(self.templates),
        }

    def reset_statistics(self):
        """重置统计信息"""
        self._total_templates_created = 0
        self._total_templates_loaded = 0
        self._total_templates_saved = 0
        self.logger.info("工作流模板管理器统计信息已重置。")

    def __enter__(self):
        """上下文管理器入口"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        if self.logger:
            self.logger.info("工作流模板管理器退出。")
        return False


def create_workflow_template_manager(
    templates_dir: str = "workflow_templates", logger: Optional[logging.Logger] = None
) -> WorkflowTemplateManager:
    """
    创建工作流模板管理器实例

    Args:
        templates_dir: 模板目录
        logger: 日志记录器

    Returns:
        WorkflowTemplateManager实例
    """
    return WorkflowTemplateManager(templates_dir, logger)
