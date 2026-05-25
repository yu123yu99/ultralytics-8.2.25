#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工作流步骤子模块

说明：
- 将核心步骤以独立函数形式暴露，便于 CLI、GUI 或脚本按需调用单个步骤，
  同时保持对现有 `AutoWorkflow` 实现的完全兼容。
- 当前实现只是对 `AutoWorkflow` 方法的轻量封装，不改变原有逻辑。
"""

from __future__ import annotations

from typing import Optional

from yolov8.core.workflow import AutoWorkflow


def run_data_preparation(workflow: Optional[AutoWorkflow] = None) -> bool:
    """运行数据准备步骤。"""
    wf = workflow or AutoWorkflow()
    return wf.run_data_preparation()


def run_training(workflow: Optional[AutoWorkflow] = None) -> bool:
    """运行训练步骤。"""
    wf = workflow or AutoWorkflow()
    return wf.run_training()


def run_optimization(workflow: Optional[AutoWorkflow] = None) -> bool:
    """运行模型优化步骤。"""
    wf = workflow or AutoWorkflow()
    return wf.run_optimization()


def run_deployment(workflow: Optional[AutoWorkflow] = None) -> bool:
    """运行部署步骤。"""
    wf = workflow or AutoWorkflow()
    return wf.run_deployment()


def run_full_workflow(resume: bool = False, workflow: Optional[AutoWorkflow] = None) -> bool:
    """
    一键运行完整工作流（数据准备 → 训练 → 优化 → 部署）。

    Args:
        resume: 是否根据状态文件从中间步骤继续
        workflow: 可选的已有 AutoWorkflow 实例
    """
    wf = workflow or AutoWorkflow()
    return wf.run_full_workflow(resume=resume)


__all__ = [
    "run_data_preparation",
    "run_training",
    "run_optimization",
    "run_deployment",
    "run_full_workflow",
]
