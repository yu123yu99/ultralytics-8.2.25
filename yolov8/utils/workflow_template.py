#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工作流模板模块
提供工作流模板管理和生成功能
"""

import logging
import os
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
        self.templates_dir = self._resolve_templates_dir(templates_dir)
        self.templates_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger or logging.getLogger(__name__)

        self.templates: Dict[str, WorkflowTemplate] = {}

        # ✅ 新增：模板统计
        self._total_templates_created = 0
        self._total_templates_loaded = 0
        self._total_templates_saved = 0

    @staticmethod
    def _resolve_templates_dir(templates_dir: Any) -> Path:
        try:
            if isinstance(templates_dir, os.PathLike):
                templates_dir = os.fspath(templates_dir)
        except (TypeError, ValueError):
            templates_dir = "workflow_templates"
        if not isinstance(templates_dir, str) or not templates_dir.strip():
            templates_dir = "workflow_templates"
        try:
            return Path(templates_dir).expanduser()
        except (TypeError, ValueError):
            return Path("workflow_templates")

    @staticmethod
    def _safe_template_name(name: Any) -> str:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("template name must be a non-empty string")
        return name.strip()

    @staticmethod
    def _safe_filename(filename: str) -> str:
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError("filename must be a non-empty string")
        candidate = Path(filename.strip())
        if candidate.is_absolute() or candidate.name != filename.strip():
            raise ValueError("filename must be a simple file name")
        return candidate.name

    def _normalize_step(self, step: Any, index: int) -> Optional[WorkflowStep]:
        if not isinstance(step, dict):
            self.logger.warning(f"跳过无效工作流步骤 #{index}: step must be an object")
            return None

        name = str(step.get("name", "") or "").strip()
        if not name:
            self.logger.warning(f"跳过无效工作流步骤 #{index}: missing name")
            return None

        config = step.get("config", {})
        if not isinstance(config, dict):
            self.logger.warning(f"工作流步骤 {name} 的 config 不是对象，已使用空配置")
            config = {}

        depends_on = step.get("depends_on", [])
        if isinstance(depends_on, str):
            depends_on = [depends_on]
        elif not isinstance(depends_on, list):
            depends_on = []
        depends_on = [
            str(item).strip()
            for item in depends_on
            if str(item).strip()
        ]

        return WorkflowStep(
            name=name,
            type=str(step.get("type", "command") or "command").strip() or "command",
            config=config,
            enabled=bool(step.get("enabled", True)),
            depends_on=depends_on,
        )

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
        name = self._safe_template_name(name)
        if not isinstance(steps, list):
            raise ValueError("steps must be a list")

        workflow_steps = []
        for index, step in enumerate(steps, start=1):
            normalized = self._normalize_step(step, index)
            if normalized is not None:
                workflow_steps.append(normalized)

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
            filename = self._safe_filename(filename)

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
            file_path = self.templates_dir / self._safe_filename(filename)

            if not file_path.exists():
                self.logger.error(f"模板文件不存在: {file_path}")
                return None

            with open(file_path, "r", encoding="utf-8") as f:
                template_dict = json.load(f)

            if not isinstance(template_dict, dict):
                raise ValueError("template root must be an object")

            raw_steps = template_dict.get("steps", [])
            if not isinstance(raw_steps, list):
                raw_steps = []
            steps = []
            for index, step in enumerate(raw_steps, start=1):
                normalized = self._normalize_step(step, index)
                if normalized is not None:
                    steps.append(normalized)

            template = WorkflowTemplate(
                name=self._safe_template_name(template_dict.get("name")),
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
